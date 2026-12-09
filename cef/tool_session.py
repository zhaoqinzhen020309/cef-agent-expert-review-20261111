"""Durable single-task native tool loop with explicit interruption policies."""
import copy
import json
import time
from pathlib import Path

from .billing import token_usage
from .patch import digest
from .store import Archive, canonical


LENGTH_RECOVERY_PROMPT = (
    'Your previous response reached the output token limit (finish_reason=length) before producing a complete '
    'action, so it was cut off. Respond more concisely and execute exactly one concrete tool action.'
)


def truncate_middle(text, max_chars=10000):
    if len(text) <= max_chars:
        return text
    if max_chars < 80:
        raise ValueError('middle truncation requires at least 80 characters')
    head = max_chars // 2
    tail = max_chars - head
    return f'{text[:head]}\n[... {len(text) - max_chars} characters omitted ...]\n{text[-tail:]}'


class ToolSessionError(RuntimeError):
    pass


class TaskPaused(RuntimeError):
    pass


class TaskBlocked(RuntimeError):
    pass


class RoundRequestBudget:
    """One durable count of model dispatch attempts per round and agent group."""

    def __init__(self, archive, round_number, group, limit):
        if type(round_number) is not int or round_number < 1:
            raise ValueError('round number must be a positive integer')
        if group not in ('algorithm', 'data'):
            raise ValueError('unknown agent group')
        if type(limit) is not int or limit < 1:
            raise ValueError('round request limit must be a positive integer')
        self.archive = archive
        self.identity = dict(round_number=round_number, group=group, limit=limit)

    def _requests(self):
        requests = [r for r in self.archive.of('round_model_request')
                    if r['round_number'] == self.identity['round_number'] and r['group'] == self.identity['group']]
        if any(r['limit'] != self.identity['limit'] for r in requests):
            raise ToolSessionError('round request limit changed')
        return requests

    def check(self):
        remaining = self.identity['limit'] - len(self._requests())
        if remaining <= 0:
            raise TaskBlocked(
                f"{self.identity['group']} round {self.identity['round_number']} model request limit "
                f"exhausted ({self.identity['limit']}); no deliverable was accepted for this task"
            )
        return remaining

    def reserve(self, task, role, turn, attempt):
        with self.archive.lock:
            remaining = self.check()
            if self.receipt(task, turn, attempt) is not None:
                raise ToolSessionError('model request attempt already reserved; refusing redispatch')
            request = dict(self.identity, task=task, role=role, turn=turn, attempt=attempt,
                           remaining_including_current=remaining)
            self.archive.add('round_model_request', request)
            return request

    def receipt(self, task, turn, attempt):
        return next((r for r in self._requests()
                     if r['task'] == task and r['turn'] == turn and r['attempt'] == attempt), None)


MISSING_PROVIDER_REQUEST = 'unknown started model outcome; require exactly one matching request'
MISSING_PROVIDER_RESPONSE = 'unknown started model outcome; missing unique provider response'
UNKNOWN_TOOL_OUTCOME = 'unknown started tool execution; refusing to repeat effects'


class ToolSession:
    recover_interrupted_models = False
    recover_interrupted_tools = frozenset()

    def __init__(self, root, model, tools, dispatch, *, role, system, payload, max_turns=None, finalize_turns=0,runtime_v2=False,pause_check=None,context_window_tokens=None,context_storage=None,completion_tools=None,checkpoint_tools=None,observation_formatter=None,round_budget=None,data_candidate_example=None,
                 compact_journal=False, replay_pure_tools=False, dispatch_call_id=False, retry_truncated=False,
                 length_retry_limit=None, tool_output_max_chars=None, max_tool_calls=None):
        if max_turns is not None and (type(max_turns) is not int or max_turns < 1):
            raise ValueError('max_turns must be None or a positive integer')
        if max_turns is None and finalize_turns:raise ValueError('unlimited tasks have no forced finalization')
        self.runtime_v2=runtime_v2
        self.compact_journal = compact_journal
        self.replay_pure_tools = replay_pure_tools
        self.dispatch_call_id = dispatch_call_id
        self.retry_truncated = retry_truncated
        if length_retry_limit is not None and (type(length_retry_limit) is not int or length_retry_limit < 0):
            raise ValueError('length_retry_limit must be a nonnegative integer')
        if tool_output_max_chars is not None and (type(tool_output_max_chars) is not int or tool_output_max_chars < 256):
            raise ValueError('tool_output_max_chars must be at least 256')
        self.length_retry_limit = length_retry_limit
        self.tool_output_max_chars = tool_output_max_chars
        if max_tool_calls is not None and (type(max_tool_calls) is not int or max_tool_calls <= 0):
            raise ValueError('max_tool_calls must be positive')
        self.max_tool_calls = max_tool_calls
        if context_window_tokens is not None and (type(context_window_tokens)is not int or context_window_tokens<=0):
            raise ValueError('context_window_tokens must be a positive model capacity')
        self.context_window_tokens=context_window_tokens
        self.context_storage=context_storage
        self.observation_formatter=observation_formatter
        self.completion_tools=set(completion_tools or [])
        self.checkpoint_tools=set(checkpoint_tools or ['checkpoint_context'])
        self.pause_check=pause_check
        self.model, self.dispatch = model, dispatch
        if type(finalize_turns) is not int or not 0 <= finalize_turns <= 8:
            raise ValueError('finalize_turns must be an integer in 0..8')
        self.finalize_turns=finalize_turns
        self.tools, self.role, self.max_turns = copy.deepcopy(tools), role, max_turns
        self.archive = Archive(Path(root) / 'session')
        self.task = str(self.archive.root.parent.resolve())
        self.round_budget = round_budget
        self.data_candidate_example = data_candidate_example
        config = getattr(model, 'config', {})
        model_identity = {k: config.get(k) for k in (
            'model_snapshot', 'endpoint', 'provider', 'route', 'wire_api',
            'model_sampling', 'max_output_tokens', 'tool_max_output_tokens')}
        if 'model_context_limit' in config:
            model_identity['model_context_limit'] = config['model_context_limit']
        if config.get('fixed_native_output_limit'):
            model_identity['fixed_native_output_limit'] = True
        identity = dict(role=role, system=system, payload=payload, tools=tools,
                        max_turns=max_turns, model=model_identity)
        if finalize_turns:identity['finalize_turns']=finalize_turns
        if runtime_v2:identity['runtime_version']=2
        if compact_journal:identity['compact_journal']=True
        if replay_pure_tools:identity['replay_pure_tools']=True
        if dispatch_call_id:identity['dispatch_call_id']=True
        if retry_truncated:identity['retry_truncated']=True
        if length_retry_limit is not None:identity['length_retry_limit']=length_retry_limit
        if tool_output_max_chars is not None:identity['tool_output_max_chars']=tool_output_max_chars
        if max_tool_calls is not None:identity['max_tool_calls']=max_tool_calls
        if context_window_tokens is not None:identity['context_window_tokens']=context_window_tokens
        if completion_tools:identity['completion_tools']=sorted(self.completion_tools)
        if checkpoint_tools:identity['checkpoint_tools']=sorted(self.checkpoint_tools)
        if observation_formatter:identity['tool_observation_policy']='research_workflow_tools_v1'
        if round_budget is not None:identity['round_request_budget'] = round_budget.identity
        if self.archive.records:
            if canonical(self.archive.of('identity')[0]) != canonical(identity):
                raise ToolSessionError('task identity mismatch')
        else:
            self.archive.add('identity', identity)
        if not self.archive.of('messages'):
            if len(self.archive.records) != 1:
                raise ToolSessionError('session has execution records but no initial messages')
            self.archive.add('messages', [dict(role='system', content=system),
                                          dict(role='user', content=canonical(payload))])
        self.messages = self.archive.of('messages')[-1]

    def _save_messages(self):
        if not self.compact_journal:
            self.archive.add('messages', copy.deepcopy(self.messages))

    def _fail(self, reason):
        self.archive.add('incomplete', dict(reason=reason))
        raise ToolSessionError(reason)

    def _tools_for_turn(self,turn):
        if self.max_turns is not None and turn>self.max_turns:
            return [tool for tool in self.tools if tool['function']['name']=='submit_candidate']
        return self.tools

    def authorize_finalization(self):
        """Explicit recovery of a legacy, fully completed research-limit stop."""
        failures=[r for r in self.archive.records if r['kind']=='incomplete']
        if (not failures or failures[-1]['data']['reason']!='task turn limit reached without accepted submission'
                or self.archive.of('submitted') or self.archive.of('finalization_authorized')):
            raise ToolSessionError('only one explicit finalization of a legacy research-limit stop is allowed')
        starts=self.archive.of('model_started')
        if len(starts)!=self.max_turns or len(self.archive.of('model_completed'))!=len(starts):
            raise ToolSessionError('unfinished model exchange cannot enter finalization')
        completed={r['call_id'] for r in self.archive.of('tool_completed')}
        if any(r['call_id'] not in completed for r in self.archive.of('tool_started')):
            raise ToolSessionError('unfinished tool cannot enter finalization')
        self.archive.add('finalization_authorized',dict(failure_seq=failures[-1]['seq'],finalize_turns=2))
        self.finalize_turns=2

    def _enter_finalization(self,turn):
        if self.max_turns is None:return
        if turn!=self.max_turns+1:return
        message=dict(role='user',content=(
            'Research response budget completed. Submission phase: use the existing observations '
            'and work files to submit the current task deliverable with submit_candidate. '
            'Only submission is available in this phase. You may submit inline content or an existing '
            'candidate path. Host validation still applies; a rejected submission returns the actual '
            f'error for correction. This phase allows at most {self.finalize_turns} responses.'))
        saved=self.archive.of('finalization_started')
        if not saved:self.archive.add('finalization_started',dict(turn=turn,message=message))
        elif saved[0]['message']!=message:raise ToolSessionError('finalization message identity mismatch')
        self.messages.append(message)
        self._save_messages()

    def _attempt_number(self, turn):
        retries = sum(r['turn'] == turn for r in self.archive.of('retry_started'))
        restored = sum(r['turn'] == turn and r['action'] == 'resend'
                       for r in self.archive.of('interrupted_model_recovery'))
        return 1 + retries + restored

    def _request_messages(self, started, reservation=None):
        if self.round_budget is not None and reservation is None:
            turn = started['turn']
            reservation = self.round_budget.receipt(self.task, turn, self._attempt_number(turn))
        messages = copy.deepcopy(self.messages)
        if any(r['turn'] == started['turn'] and r.get('reason') == 'length'
               for r in self.archive.of('retry_started')):
            if self.length_retry_limit is not None:
                # The immutable history remains suitable for replay and the prefix cache.
                messages[-1]['content'] = (messages[-1]['content'] or '') + '\n\n' + LENGTH_RECOVERY_PROMPT
            else:
                messages.append(dict(role='user', content=(
                    'The preceding response exceeded its output limit and was discarded. '
                    'Use brief reasoning and make one focused tool call or submit an existing validated result. '
                    'Use checkpoint_context with a short summary if more investigation is needed.')))
        if reservation and reservation['remaining_including_current'] <= 3:
            remaining = reservation['remaining_including_current']
            messages.append(dict(role='user', content=(
                f'Round request budget: {remaining} model request(s) remaining for this agent group, '
                'including this request. Prioritize a validated deliverable and submit it before the limit.'
            )))
        return messages

    def _check_round_budget(self, started=None):
        if self.tool_limit_reached():
            raise TaskBlocked('session tool call limit reached')
        if self.round_budget is None:
            return None
        try:
            if started is None:
                self.round_budget.check()
                return None
            turn = started['turn']
            return self.round_budget.reserve(self.task, self.role, turn, self._attempt_number(turn))
        except TaskBlocked as error:
            self.archive.add('blocked', dict(reason=str(error), cause='round_request_limit',
                                             **self.round_budget.identity))
            raise

    def _record_model_usage(self, started, reply, outcome):
        turn = started['turn']
        attempt = self._attempt_number(turn)
        if any(r['turn'] == turn and r['attempt'] == attempt for r in self.archive.of('model_request_usage')):
            return
        self.archive.add('model_request_usage', dict(turn=turn, attempt=attempt, role=self.role,
            outcome=outcome, token_usage=reply.get('token_usage') or token_usage(reply.get('usage'))))

    def _provider_requests(self, started):
        provider = getattr(self.model, 'archive', None)
        boundary = started.get('provider_start_seq')
        retries = [r for r in self.archive.of('retry_started') if r['turn'] == started['turn']]
        if retries:
            boundary = retries[-1]['provider_start_seq']
        if provider is None or boundary is None:
            raise ToolSessionError('unknown started model outcome; missing provider journal')
        messages = self._request_messages(started)
        requests = [r for r in provider.records if r['kind'] == 'provider_request'
                    and r['seq'] >= boundary and r['data'].get('role') == self.role
                    and (r['data'].get('messages') == messages or
                         r['data'].get('messages_sha256') == digest(canonical(messages)))
                    and r['data'].get('request_parameters', {}).get('tools') == self._tools_for_turn(started['turn'])]
        return provider, boundary, requests

    def _pending_attempt(self, started):
        provider, _, requests = self._provider_requests(started)
        if len(requests) != 1:
            raise ToolSessionError(MISSING_PROVIDER_REQUEST)
        request = requests[0]
        responses = [r for r in provider.records if r['kind'] == 'provider_response'
                     and r['data'].get('request_seq') == request['seq']]
        if len(responses) != 1:
            raise ToolSessionError(MISSING_PROVIDER_RESPONSE)
        return request, responses[0]

    def authorize_failed_exchange_retry(self, *, automatic=False):
        """Authorize one redispatch of one fully recorded network failure.

        Calling this method is an explicit host operation. It never sends a
        request, erases failures, or authorizes a missing/uncertain outcome.
        The next run consumes this receipt before dispatch; further failures
        require a new explicit authorization and retain their original usage.
        """
        completed = {r['turn'] for r in self.archive.of('model_completed')}
        pending = [r for r in self.archive.of('model_started') if r['turn'] not in completed]
        if len(pending) != 1 or self.archive.of('submitted'):
            raise ToolSessionError('retry requires exactly one pending model exchange')
        if not self.compact_journal:
            self.messages = copy.deepcopy(self.archive.of('messages')[-1])
        request, response = self._pending_attempt(pending[0])
        result = response['data']
        if result.get('message'):
            raise ToolSessionError('recorded usable message cannot be retried; resume adopts it')
        if not self._recorded_transport_failure(result):
            raise ToolSessionError('only fully recorded network failures may be explicitly retried')
        used = {r.get('authorization_seq') for r in self.archive.of('retry_started')}
        if any(r['kind'] == 'retry_authorized' and r['seq'] not in used
               and r['data']['failed_request_seq'] == request['seq'] for r in self.archive.records):
            raise ToolSessionError('this failed exchange already has an unused retry authorization')
        receipt = dict(turn=pending[0]['turn'], failed_request_seq=request['seq'],
                       failed_response_seq=response['seq'], messages=copy.deepcopy(self.messages))
        if automatic:
            receipt['automatic'] = True
        self.archive.add('retry_authorized', receipt)
        return receipt

    def _after_interruption_recovery(self, event):
        """A host may attach run-level accounting to the durable session audit."""

    def _interrupted_tail(self, start, reasons, *, model=False):
        for row in self.archive.records[start['seq'] + 1:]:
            data = row['data']
            if row['kind'] == 'paused':
                continue
            if row['kind'] == 'incomplete' and data['reason'] in reasons:
                continue
            if model and row['kind'] == 'model_request_usage' and data['turn'] == start['data']['turn']:
                continue
            return False
        return True

    def _can_recover_failure(self, failure):
        reason = failure['data']['reason']
        if self.recover_interrupted_models and reason in (MISSING_PROVIDER_REQUEST, MISSING_PROVIDER_RESPONSE):
            finished = {row['turn'] for row in self.archive.of('model_completed')}
            return any(row['turn'] not in finished for row in self.archive.of('model_started'))
        if self.replay_pure_tools and reason == UNKNOWN_TOOL_OUTCOME:
            finished = {row['call_id'] for row in self.archive.of('tool_completed')}
            return any(row['call_id'] not in finished and
                       row['call'].get('function', {}).get('name') in self.recover_interrupted_tools
                       for row in self.archive.of('tool_started'))
        return False

    def _recover_interrupted_model(self, started):
        turn = started['turn']
        marker = next(row for row in reversed(self.archive.records)
                      if row['kind'] in ('model_started', 'retry_started') and row['data']['turn'] == turn)
        reasons = (MISSING_PROVIDER_REQUEST, MISSING_PROVIDER_RESPONSE)
        if not self._interrupted_tail(marker, reasons, model=True):
            return None
        try:
            provider, boundary, matching = self._provider_requests(started)
        except ToolSessionError:
            return None
        requests = [row for row in provider.records[boundary:] if row['kind'] == 'provider_request']
        if boundary > len(provider.records) or requests != matching or len(requests) > 1:
            return None
        request_seq = requests[0]['seq'] if requests else None
        responses = [row for row in provider.of('provider_response') if row.get('request_seq') == request_seq
                     and request_seq is not None]
        if responses:
            # The usual continuation adopts the response. Clear an old lookup failure,
            # if present, without adding a new billable attempt.
            if len(responses) == 1 and any(row['kind'] == 'incomplete'
                                          for row in self.archive.records[marker['seq'] + 1:]):
                event = self.archive.recover_tail(marker, 'interrupted_model_recovery',
                    dict(turn=turn, attempt=self._attempt_number(turn), provider_start_seq=boundary,
                         request_seq=request_seq, action='adopt'), marker['data'])
                self._after_interruption_recovery(event)
            return None
        usage = {}
        if request_seq is not None:
            order = sum(row['kind'] == 'provider_request' for row in provider.records[:request_seq])
            charge = next((row for row in provider.of('charge') if row['resource'] == 'llm_tokens'
                           and row.get('hold_id') == f'provider_{order}' and row.get('usage_known')), None)
            if charge is not None:
                usage = charge.get('token_usage') or token_usage(charge.get('actual_usage'))
        renewed = dict(marker['data'], provider_start_seq=len(provider.records))
        event = self.archive.recover_tail(marker, 'interrupted_model_recovery',
            dict(turn=turn, attempt=self._attempt_number(turn), provider_start_seq=boundary, request_seq=request_seq,
                 action='resend', token_usage=usage), renewed)
        self._after_interruption_recovery(event)
        print(f'{self.role} | response={turn} | resending interrupted model request', flush=True)
        reply = self._exchange(renewed if marker['kind'] == 'model_started' else started)
        self.archive.add('model_completed', dict(turn=turn, response=reply))
        return reply

    def _recover_model(self, started):
        """Adopt an already fsync'd provider response after a host interruption."""
        if self.recover_interrupted_models:
            reply = self._recover_interrupted_model(started)
            if reply is not None:
                return reply
        retries = [r for r in self.archive.of('retry_started') if r['turn'] == started['turn']]
        provider = getattr(self.model, 'archive', None)
        if (retries and retries[-1].get('reason') in ('length', 'transport') and provider is not None
                and not any(r['kind'] == 'provider_request' and r['seq'] >= retries[-1]['provider_start_seq']
                            for r in provider.records)):
            reply = self._exchange(started)
            self.archive.add('model_completed', dict(turn=started['turn'], response=reply))
            return reply
        try:
            request, recorded = self._pending_attempt(started)
        except ToolSessionError as error:
            self._fail(str(error))
        result = recorded['data']
        if not result.get('error_chain') and result.get('message'):
            self._record_model_usage(started, result, 'completed')
            reply = dict(message=result['message'],
                         finish_reason=result.get('effective_finish_reason') or result['finish_reason'])
            if result.get('usage'):reply['usage']=result['usage']
        else:
            self._record_model_usage(started, result, 'failed')
            if self.retry_truncated and result.get('finish_reason') == 'length':
                self._prepare_length_retry(started, request)
                reply = self._exchange(started)
                self.archive.add('model_completed', dict(turn=started['turn'], response=reply))
                return reply
            self._check_round_budget()
            used = {r.get('authorization_seq') for r in self.archive.of('retry_started')}
            matches = [r for r in self.archive.records if r['kind'] == 'retry_authorized'
                       and r['seq'] not in used and r['data']['turn'] == started['turn']
                       and r['data']['failed_request_seq'] == request['seq']
                       and r['data']['failed_response_seq'] == recorded['seq']
                       and r['data']['messages'] == self.messages]
            if not matches and self._can_reconnect(result):
                self._prepare_reconnect(started)
                return self._recover_model(started)
            if len(matches) != 1:
                self._fail('recorded model exchange failed; explicit retry authorization required')
            retry = dict(turn=started['turn'], authorization_seq=matches[0]['seq'],
                         provider_start_seq=len(self.model.archive.records))
            if matches[0]['data'].get('automatic'):
                retry['reason'] = 'transport'
            self.archive.add('retry_started', retry)
            reply = self._exchange(started)
        self.archive.add('model_completed', dict(turn=started['turn'], response=reply))
        return reply

    @staticmethod
    def _recorded_transport_failure(result):
        if 'retryable_transport' in result:
            return result['retryable_transport'] is True
        errors = result.get('error_chain') or []
        # Older receipts only expose the top-level exception class name.
        return bool(errors) and errors[0].partition(':')[0] in {
            'APIConnectionError', 'APITimeoutError', 'InternalServerError', 'RateLimitError',
            'TransportError', 'ReadError', 'WriteError', 'ConnectError', 'CloseError',
            'RemoteProtocolError', 'ProxyError', 'ReadTimeout', 'WriteTimeout', 'ConnectTimeout',
            'PoolTimeout', 'TimeoutException',
        }

    def _can_reconnect(self, result):
        return (getattr(self.model, 'automatic_network_recovery', False)
                and not result.get('message') and self._recorded_transport_failure(result))

    def _prepare_length_retry(self, started, request):
        turn = started['turn']
        retries = sum(r['turn'] == turn and r.get('reason') == 'length' for r in self.archive.of('retry_started'))
        if self.length_retry_limit is None:
            exhausted = retries >= 1
            reason = 'model exceeded its output limit twice on the same turn'
        else:
            exhausted = retries >= self.length_retry_limit
            reason = 'session model output-limit recovery budget exhausted'
        if exhausted:
            self.archive.add('blocked', dict(reason=reason, cause='model_output_limit'))
            raise TaskBlocked(reason)
        self._check_round_budget()
        self.archive.add('retry_started', dict(turn=turn, reason='length', failed_request_seq=request['seq'],
                         provider_start_seq=len(self.model.archive.records)))
        print(f'{self.role} | response={turn} truncated | retry with a concise response', flush=True)

    def _prepare_reconnect(self, started):
        delays = (2, 5, 10, 20)
        retries = sum(row['turn'] == started['turn'] for row in self.archive.of('network_reconnect_wait'))
        if retries >= len(delays):
            raise ToolSessionError(f'network retry limit reached for response {started["turn"]}')
        receipt = self.authorize_failed_exchange_retry(automatic=True)
        delay = delays[retries]
        self.archive.add('network_reconnect_wait', dict(turn=started['turn'],
            failed_request_seq=receipt['failed_request_seq'], seconds=delay,
            policy='automatic transport retry; unknown usage retained; no tool replay'))
        print(f'{self.role} | connection interrupted; reconnect in {delay}s | response={started["turn"]}', flush=True)
        for _ in range(delay):
            self._check_pause()
            time.sleep(1)
        self._check_pause()

    def _exchange(self, started):
        while True:
            self._check_pause()
            reservation = self._check_round_budget(started)
            try:
                reply = self.model.exchange(self._request_messages(started, reservation),
                    self._tools_for_turn(started['turn']), self.role)
            except Exception as original:
                try:
                    request, recorded = self._pending_attempt(started)
                except ToolSessionError:
                    self._record_model_usage(started, {}, 'failed_without_provider_usage')
                    self._check_round_budget()
                    raise original
                self._record_model_usage(started, recorded['data'], 'failed')
                if self.retry_truncated and recorded['data'].get('finish_reason') == 'length':
                    self._prepare_length_retry(started, request)
                    continue
                self._check_round_budget()
                if not self._can_reconnect(recorded['data']):
                    raise
                self._prepare_reconnect(started)
                # Pause checks may append records; locate the durable receipt.
                authorization = next(r for r in reversed(self.archive.records)
                    if r['kind']=='retry_authorized' and r['data']['failed_request_seq']==request['seq'])
                self.archive.add('retry_started', dict(turn=started['turn'], reason='transport',
                    authorization_seq=authorization['seq'], provider_start_seq=len(self.model.archive.records)))
            else:
                self._record_model_usage(started, reply, 'completed')
                return reply

    def run(self):
        submitted = self.archive.of('submitted')
        if submitted:
            return submitted[-1]['value']
        if self.archive.of('blocked'):raise TaskBlocked(self.archive.of('blocked')[-1]['reason'])
        failures = [r for r in self.archive.records if r['kind'] == 'incomplete']
        authorizations = [r for r in self.archive.records if r['kind'] == 'retry_authorized']
        final=self.archive.of('finalization_authorized')
        final_recovery=bool(final and failures and final[-1]['failure_seq']==failures[-1]['seq'])
        if final_recovery:self.finalize_turns=final[-1]['finalize_turns']
        if (failures and not final_recovery and not self._can_recover_failure(failures[-1])
                and (not authorizations or failures[-1]['seq'] > authorizations[-1]['seq'])):
            raise ToolSessionError(failures[-1]['data']['reason'])
        starts = self.archive.of('tool_started')
        completed = {r['call_id']: r for r in self.archive.of('tool_completed')}
        if not self.replay_pure_tools and any(r['call_id'] not in completed for r in starts):
            self._fail(UNKNOWN_TOOL_OUTCOME)
        # Rebuild messages from completed events, including crashes between a
        # completed tool/response fsync and its messages snapshot.
        initial = self.archive.of('messages')[0]
        self.messages = copy.deepcopy(initial)
        responses = {r['turn']: r['response'] for r in self.archive.of('model_completed')}
        for started in self.archive.of('model_started'):
            turn = started['turn']
            self._enter_finalization(turn)
            reply = responses.get(turn)
            if reply is None:
                reply = self._recover_model(started)
            value, accepted = self._consume(reply, turn, completed)
            if accepted:
                return value
        turns = len(self.archive.of('model_started'))
        while self.max_turns is None or turns < self.max_turns+self.finalize_turns:
            self._check_pause()
            self._check_round_budget()
            turns += 1
            if self.runtime_v2 and getattr(self.model,'config',{}).get('console_progress'):
                print(f'{self.role} | response={turns}',flush=True)
            self._enter_finalization(turns)
            provider = getattr(self.model, 'archive', None)
            started = dict(turn=turns,
                provider_start_seq=len(provider.records) if provider is not None else None)
            self.archive.add('model_started', started)
            reply = self._exchange(started)
            self.archive.add('model_completed', dict(turn=turns, response=reply))
            value, accepted = self._consume(reply, turns, completed)
            if accepted:
                return value
        self._fail('task submission phase exhausted without accepted submission' if self.finalize_turns else 'task turn limit reached without accepted submission')

    def _check_pause(self):
        if self.pause_check and self.pause_check():
            self.archive.add('paused',dict(reason='pause requested; no new tool/model execution started'))
            raise TaskPaused('pause requested at a task boundary')

    def tool_limit_reached(self):
        return self.max_tool_calls is not None and len(self.archive.of('tool_started')) >= self.max_tool_calls

    def _tool_content(self, observation):
        text = canonical(observation)
        limit = self.tool_output_max_chars
        if limit is None or len(text) <= limit:
            return text
        metadata = {key: observation[key] for key in ('budget_status', 'budget_reminder')
                    if isinstance(observation, dict) and key in observation}
        return canonical(dict(truncated=True, preview=truncate_middle(text, limit), **metadata))

    def _tool_result(self, result, turn):
        return result

    def _consume(self, reply, turn, completed):
        previous_bytes=len(canonical(self.messages).encode('utf-8'))
        message = reply.get('message')
        finish = reply.get('finish_reason')
        if not isinstance(message, dict) or message.get('role') != 'assistant':
            self._fail('invalid assistant message')
        if finish not in ('stop', 'tool_calls'):
            self._fail('incomplete model response: ' + str(finish))
        calls = message.get('tool_calls') or []
        if finish != 'tool_calls' or not calls:
            if self.runtime_v2:
                if message.get('refusal'):
                    self.archive.add('blocked',dict(reason=message['refusal']))
                    raise TaskBlocked(message['refusal'])
                # A normal text ending is not proof that execution is blocked.
                # Check the actual missing delivery, without judging the prose.
                self.messages.append(copy.deepcopy(message))
                submission = 'evaluate_on_dev' if 'evaluate_on_dev' in self.completion_tools else 'submit_candidate'
                self.messages.append(dict(role='user',content=(
                    'Task delivery check: a deliverable was not submitted to host validation. '
                    'The task is still active and the same tools are available. Continue investigation '
                    f'or submit the deliverable with {submission}. Use report_blocker if an actual '
                    'external condition prevents proceeding.')))
                if not any(r['turn']==turn for r in self.archive.of('delivery_check_failed')):
                    self.archive.add('delivery_check_failed',dict(turn=turn,submitted=False))
                self._save_messages()
                self._manage_context(reply,turn,previous_bytes,set())
                return None,False
            self._fail('model stopped without submit_candidate')
        if not isinstance(calls, list):
            self._fail('invalid tool_calls')
        ids = [c.get('id') for c in calls if isinstance(c, dict)]
        previous_ids = {m['tool_call_id'] for m in self.messages if m.get('role') == 'tool'}
        if len(ids) != len(calls) or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids) or previous_ids.intersection(ids):
            self._fail('invalid or reused tool call IDs')
        for index, call in enumerate(calls):
            function = call.get('function')
            if isinstance(function, dict) and function.get('name') == 'submit_candidate' and index != len(calls)-1:
                self._fail('submit_candidate must be the last call in its assistant response')
        self.messages.append(copy.deepcopy(message))
        self._save_messages()
        names = {t['function']['name'] for t in self._tools_for_turn(turn)}
        automatic=None
        for call in calls:
            call_id = call['id']
            raw_function = call.get('function')
            function = raw_function if isinstance(raw_function, dict) else {}
            name = function.get('name')
            existing = completed.get(call_id)
            if existing:
                if existing['call'] != call:
                    self._fail('tool call identity mismatch on resume')
                result = existing['result']
            elif automatic is not None or (self.tool_limit_reached() and not any(
                    r['call_id'] == call_id for r in self.archive.of('tool_started'))):
                result=dict(ok=False,accepted=False,not_executed=True,
                    reason=('The host already verified this task goal; remaining calls were not executed.'
                            if automatic is not None else 'Session tool call limit reached.'))
                result = self._tool_result(result, turn)
                record=dict(turn=turn,call_id=call_id,call=call,result=result)
                self.archive.add('tool_completed',record);completed[call_id]=record
            else:
                self._check_pause()
                start = next((r for r in self.archive.records
                              if r['kind'] == 'tool_started' and r['data']['call_id'] == call_id), None)
                identity = dict(turn=turn, call_id=call_id, call=call)
                if start is None:
                    self.archive.add('tool_started', identity)
                elif not self.replay_pure_tools or start['data'] != identity:
                    self._fail(UNKNOWN_TOOL_OUTCOME)
                elif name in self.recover_interrupted_tools:
                    if not self._interrupted_tail(start, (UNKNOWN_TOOL_OUTCOME,)):
                        self._fail(UNKNOWN_TOOL_OUTCOME)
                    event = self.archive.recover_tail(start, 'interrupted_tool_recovery',
                        dict(turn=turn, call_id=call_id, tool=name), identity)
                    self._after_interruption_recovery(event)
                    print(f'{self.role} | response={turn} | replaying interrupted tool {name}', flush=True)
                try:
                    if not isinstance(raw_function, dict):
                        raise ValueError('tool function must be a JSON object')
                    if call.get('type') != 'function' or name not in names:
                        raise ValueError('unknown or invalid function tool: ' + str(name))
                    args = json.loads(function['arguments'])
                    if not isinstance(args, dict):
                        raise ValueError('tool arguments must be a JSON object')
                    canonical(args)
                    dispatch_options = {'call_id': call_id} if self.dispatch_call_id else {}
                    result = self.dispatch(name, args, **dispatch_options)
                    canonical(result)
                except (ValueError, TypeError, KeyError) as error:
                    result = dict(error=dict(type=type(error).__name__, message=str(error)))
                    if self.data_candidate_example is not None and name in ('submit_candidate', 'measure_data_candidate'):
                        result['minimal_valid_json'] = self.data_candidate_example(keep=False)
                result = self._tool_result(result, turn)
                record = dict(turn=turn, call_id=call_id, call=call, result=result)
                self.archive.add('tool_completed', record)
                completed[call_id] = record
            observation=self.observation_formatter(name,result) if self.observation_formatter else result
            self.messages.append(dict(role='tool', tool_call_id=call_id, content=self._tool_content(observation)))
            self._save_messages()
            if name in self.completion_tools and isinstance(result,dict) and result.get('task_completion',{}).get('accepted') is True:
                automatic=dict(call_id=call_id,value=result['task_completion']['value'],completion_kind='verified_goal')
            if name == 'submit_candidate' and isinstance(result, dict) and result.get('accepted') is True:
                if 'value' not in result:
                    self._fail('accepted submission missing host validated value')
                self.archive.add('submitted', dict(call_id=call_id, value=result['value']))
                return result['value'], True
            if self.runtime_v2 and name=='report_blocker' and result.get('blocked'):
                self.archive.add('blocked',result)
                raise TaskBlocked(result['reason'])
        if automatic is not None:
            self.archive.add('submitted',automatic)
            return automatic['value'],True
        checkpoints=[completed[c['id']]['result'] for c in calls
                     if isinstance(c.get('function'),dict) and c['function'].get('name') in self.checkpoint_tools
                     and completed[c['id']]['result'].get('context_checkpoint')]
        if self.runtime_v2 and checkpoints:
            checkpoint=checkpoints[-1]['context_checkpoint']
            recent=[dict(tool=c.get('function'),result=completed[c['id']]['result']) for c in calls]
            self.messages=copy.deepcopy(self.archive.of('messages')[0])+[dict(role='user',content=canonical(dict(
                continuation='Continue the same task from this saved checkpoint. Full prior executions remain readable by artifact ID.',
                checkpoint=checkpoint,recent_tool_results=recent)))]
            key=calls[-1]['id']
            if not any(r['call_id']==key for r in self.archive.of('context_restarted')):
                self.archive.add('context_restarted',dict(call_id=key,checkpoint=checkpoint))
            self._save_messages()
        elif self.runtime_v2:
            self._manage_context(reply,turn,previous_bytes,{c['id'] for c in calls})
        return None, False

    def _manage_context(self,reply,turn,previous_bytes,current_call_ids):
        usage=reply.get('usage') or {}
        tokens=usage.get('prompt_tokens')
        if self.context_window_tokens is None or type(tokens)is not int:return
        output=getattr(self.model,'config',{}).get('tool_max_output_tokens',
            getattr(self.model,'config',{}).get('max_output_tokens',0))
        # Provider prompt usage is measured. Newly appended UTF-8 bytes are a
        # conservative growth allowance, not a tokenizer or a billing count.
        growth=max(0,len(canonical(self.messages).encode('utf-8'))-previous_bytes)
        if tokens+growth+output<self.context_window_tokens:return
        pruned=[]
        if self.context_storage:
            for message in self.messages:
                if message.get('role')!='tool' or message.get('tool_call_id') in current_call_ids:continue
                content=message.get('content','')
                pointer=dict(context_pruned=True,artifact_id='',
                    detail='Full original tool result is preserved. Read artifact_id or analyze it with run_python.')
                # Never replace a result by a longer pointer, or prune twice.
                try:old=json.loads(content)
                except (TypeError,ValueError):old=None
                if isinstance(old,dict) and old.get('context_pruned'):continue
                if len(content)<=len(canonical(pointer))+100:continue
                pointer['artifact_id']=self.context_storage(content)
                if isinstance(old,dict):
                    for key in ('ok','error','accepted','validation_errors','receipt','validation_receipt',
                                'candidate_source_id','source_id','parent_id','working_source_id',
                                'open_questions','next_action'):
                        if key in old:pointer[key]=old[key]
                    # A submission value carries the exact candidate identity even
                    # when its full package is retained only in the raw artifact.
                    value=old.get('value')
                    if isinstance(value,dict):
                        pointer['candidate_context']={k:value[k] for k in (
                            'candidate_source_id','parent_or_target_id','open_questions') if k in value}
                message['content']=canonical(pointer)
                pruned.append(dict(tool_call_id=message['tool_call_id'],artifact_id=pointer['artifact_id'],original_characters=len(content)))
        if pruned and not any(r['turn']==turn for r in self.archive.of('context_pruned')):
            self.archive.add('context_pruned',dict(turn=turn,results=pruned,prompt_tokens=tokens,
                context_window_tokens=self.context_window_tokens))
        # Use bytes only as an upper bound for the remaining serialized context;
        # do not subtract removed bytes from measured tokens as if interchangeable.
        if len(canonical(dict(messages=self.messages,tools=self.tools)).encode('utf-8'))+output>=self.context_window_tokens:
            notice=dict(role='user',content=canonical(dict(context_maintenance=dict(
                observed_prompt_tokens=tokens,context_window_tokens=self.context_window_tokens,
                reserved_output_tokens=output,
                next_action='Save current findings, open questions and work artifact IDs with checkpoint_context before continuing a long investigation. The goal and tools remain available; full raw results are retained.'))))
            self.messages.append(notice)
            if not any(r['turn']==turn for r in self.archive.of('context_pressure')):
                self.archive.add('context_pressure',dict(turn=turn,prompt_tokens=tokens,context_window_tokens=self.context_window_tokens))
        self._save_messages()
