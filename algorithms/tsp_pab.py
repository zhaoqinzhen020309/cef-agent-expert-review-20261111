import time
import random
import heapq


def _construct_nearest_neighbor(instance):
    d = instance['distance_matrix']
    n = len(d)
    if n <= 1:
        return list(range(n))
    route = [0]
    remaining = set(range(1, n))
    while remaining:
        last = route[-1]
        row = d[last]
        nxt = min(remaining, key=lambda j: (row[j], j))
        route.append(nxt)
        remaining.remove(nxt)
    return route


def _make_candidates(instance, deadline, max_k=14):
    d = instance['distance_matrix']
    n = len(d)
    if n <= 1:
        return []
    k = min(n - 1, max_k)
    cand = [[] for _ in range(n)]
    for i in range(n):
        if time.monotonic() >= deadline:
            break
        row = d[i]
        nearest = heapq.nsmallest(k + 1, range(n), key=lambda j: (row[j], j))
        lst = []
        for v in nearest:
            if v != i:
                lst.append(v)
                if len(lst) >= k:
                    break
        cand[i] = lst
    for i in range(n):
        if time.monotonic() >= deadline:
            break
        base = cand[i]
        if not base:
            continue
        need = k - len(base)
        if need <= 0:
            continue
        seen = set(base)
        seen.add(i)
        extra = []
        for c in base[:8]:
            for v in cand[c]:
                if v not in seen:
                    seen.add(v)
                    extra.append(v)
                    if len(extra) >= need:
                        break
            if len(extra) >= need:
                break
        if extra:
            cand[i] = base + extra
    return cand


def _reverse_segment(route, pos, l, r):
    while l < r:
        a = route[l]
        b = route[r]
        route[l] = b
        route[r] = a
        pos[b] = l
        pos[a] = r
        l += 1
        r -= 1


def _try_two_opt_node(route, pos, d, cand, node, deadline, eps):
    n = len(route)
    if n < 4:
        return None
    i = pos[node]
    a = node
    b = route[(i + 1) % n]
    for c in cand[a]:
        if time.monotonic() >= deadline:
            return None
        j = pos[c]
        if j == i or j == (i + 1) % n or j == (i - 1) % n:
            continue
        dd = route[(j + 1) % n]
        delta = d[a][c] + d[b][dd] - d[a][b] - d[c][dd]
        if delta < -eps:
            if i < j:
                l = i + 1
                r = j
            else:
                l = j + 1
                r = i
            if l <= r:
                _reverse_segment(route, pos, l, r)
            return [a, b, c, dd]
    return None


def _try_or_opt_node(route, pos, d, cand, node, deadline, eps):
    n = len(route)
    if n < 4:
        return None
    p = pos[node]
    for length in (1, 2, 3):
        if length >= n:
            continue
        for off in range(length):
            i = p - off
            if i < 0 or i + length > n:
                continue
            first = route[i]
            last = route[i + length - 1]
            prev = route[i - 1] if i > 0 else route[-1]
            nxt = route[i + length] if i + length < n else route[0]
            merged = []
            seen = set()
            for c in cand[first]:
                if c not in seen:
                    seen.add(c)
                    merged.append(c)
            for c in cand[last]:
                if c not in seen:
                    seen.add(c)
                    merged.append(c)
            scan_count = 0
            for c in merged:
                if (scan_count & 3) == 0 and time.monotonic() >= deadline:
                    return None
                scan_count += 1
                cpos = pos[c]
                if cpos >= i and cpos < i + length:
                    continue
                if cpos == i - 1 or cpos == (i - 1) % n:
                    continue
                cnext = route[(cpos + 1) % n]
                base = d[prev][nxt] - d[prev][first] - d[last][nxt] - d[c][cnext]
                df = base + d[c][first] + d[last][cnext]
                dr = base + d[c][last] + d[first][cnext]
                use_rev = False
                if df < -eps and dr < -eps:
                    if dr < df:
                        use_rev = True
                elif df < -eps:
                    pass
                elif dr < -eps:
                    use_rev = True
                else:
                    continue
                seg = route[i:i + length]
                if use_rev:
                    seg = seg[::-1]
                rest = route[:i] + route[i + length:]
                idx = 0
                while idx < len(rest) and rest[idx] != c:
                    idx += 1
                if idx >= len(rest):
                    continue
                new_route = rest[:idx + 1] + seg + rest[idx + 1:]
                route[:] = new_route
                j = idx + 1
                lo = i if i < j else j
                hi1 = i + length - 1
                hi2 = j + length - 1
                hi = hi1 if hi1 > hi2 else hi2
                k = lo
                while k <= hi:
                    pos[new_route[k]] = k
                    k += 1
                affected = [prev, nxt, c, cnext, first, last]
                return route, pos, affected
    return None


def _local_search(route, pos, d, cand, deadline, rng, eps, init_nodes=None):
    n = len(route)
    if n < 4:
        return route, pos
    if init_nodes is None:
        queue = list(range(n))
        rng.shuffle(queue)
    else:
        queue = _unique_nodes(init_nodes, n)
        if not queue:
            queue = list(range(n))
        rng.shuffle(queue)
    in_queue = [False] * n
    for v in queue:
        in_queue[v] = True
    head = 0
    while head < len(queue):
        if time.monotonic() >= deadline:
            break
        node = queue[head]
        head += 1
        in_queue[node] = False
        aff = _try_two_opt_node(route, pos, d, cand, node, deadline, eps)
        if aff is not None:
            for v in aff:
                if not in_queue[v]:
                    in_queue[v] = True
                    queue.append(v)
            continue
        res = _try_or_opt_node(route, pos, d, cand, node, deadline, eps)
        if res is not None:
            route, pos, aff = res
            for v in aff:
                if not in_queue[v]:
                    in_queue[v] = True
                    queue.append(v)
            continue
    return route, pos


def _unique_nodes(vals, n):
    out = []
    seen = set()
    for v in vals:
        if v < 0 or v >= n:
            continue
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _edge_weights(route, d):
    n = len(route)
    weights = [0.0] * n
    if n <= 1:
        return weights
    for p in range(n):
        a = route[(p - 1) % n]
        b = route[p]
        val = d[a][b]
        weights[p] = val * val
    return weights


def _weighted_choice(rng, weights, total):
    m = len(weights)
    if m <= 0:
        return 0
    if total <= 0.0:
        return rng.randrange(m)
    target = rng.random() * total
    acc = 0.0
    for idx in range(m):
        acc += weights[idx]
        if acc > target:
            return idx
    return m - 1


def _perturb(route, rng, d=None):
    n = len(route)
    if n < 4:
        return []
    if n < 8:
        l = rng.randrange(n)
        r = rng.randrange(n)
        if l > r:
            l, r = r, l
        if l < r:
            route[l:r + 1] = route[l:r + 1][::-1]
            changed = [route[(l - 1) % n], route[l], route[r], route[(r + 1) % n]]
            return _unique_nodes(changed, n)
        return []
    weights = _edge_weights(route, d) if d is not None else None
    kind = rng.random()
    if kind < 0.35:
        length = rng.randrange(2, n - 1)
        if weights is not None:
            eligible = weights[:n - length + 1]
            total = 0.0
            for val in eligible:
                total += val
            start = _weighted_choice(rng, eligible, total)
        else:
            start = rng.randrange(0, n - length + 1)
        route[start:start + length] = route[start:start + length][::-1]
        changed = [route[(start - 1) % n], route[start], route[start + length - 1], route[(start + length) % n]]
        return _unique_nodes(changed, n)
    if kind < 0.70:
        maxlen = min(3, n - 1)
        length = rng.randrange(1, maxlen + 1)
        if weights is not None:
            eligible = weights[:n - length + 1]
            total = 0.0
            for val in eligible:
                total += val
            start = _weighted_choice(rng, eligible, total)
        else:
            start = rng.randrange(0, n - length + 1)
        seg = route[start:start + length]
        removed = route[:start] + route[start + length:]
        m = len(removed)
        idx = rng.randrange(m + 1)
        for _ in range(4):
            if abs(idx - start) >= 2:
                break
            idx = rng.randrange(m + 1)
        if rng.random() < 0.5:
            seg = seg[::-1]
        new = removed[:idx] + seg + removed[idx:]
        route[:] = new
        changed = []
        for p in (start - 1, start, start + length - 1, start + length, idx - 1, idx, idx + length - 1, idx + length):
            changed.append(route[p % n])
        return _unique_nodes(changed, n)
    positions = list(range(1, n))
    cut_weights = list(weights[1:n]) if weights is not None else [1.0] * (n - 1)
    chosen = []
    for _ in range(3):
        if not positions:
            break
        total = 0.0
        for val in cut_weights:
            total += val
        idx = _weighted_choice(rng, cut_weights, total)
        chosen.append(positions[idx])
        positions.pop(idx)
        cut_weights.pop(idx)
    cuts = sorted(chosen)
    a = cuts[0]
    b = cuts[1]
    c = cuts[2]
    new = route[:a] + route[b:c] + route[a:b] + route[c:]
    changed = []
    for p in (a - 1, a, b - 1, b, c - 1, c):
        changed.append(route[p % n])
    route[:] = new
    return _unique_nodes(changed, n)


def _localized_kick(route, rng, d=None):
    n = len(route)
    if n < 16:
        return _perturb(route, rng, d)
    w = max(8, n // 5)
    if w > n - 2:
        w = n - 2
    if w < 3:
        return _perturb(route, rng, d)
    if d is not None:
        edge_w = _edge_weights(route, d)
        total = 0.0
        for val in edge_w:
            total += val
        c = _weighted_choice(rng, edge_w, total)
    else:
        c = rng.randrange(n)
    base = (c - (w // 2)) % n
    work = route[base:] + route[:base]
    kind = rng.random()
    changed = []
    if kind < 0.35:
        upper = max(3, min(w, n - 2))
        if upper <= 2:
            return _perturb(route, rng, d)
        length = rng.randrange(2, upper)
        start = rng.randrange(0, w - length + 1)
        work[start:start + length] = work[start:start + length][::-1]
        changed = [work[(start - 1) % w], work[start], work[start + length - 1], work[(start + length) % w]]
    elif kind < 0.70:
        maxlen = min(3, w - 1, n - 1)
        if maxlen < 1:
            return _perturb(route, rng, d)
        length = rng.randrange(1, maxlen + 1)
        start = rng.randrange(0, w - length + 1)
        seg = work[start:start + length]
        removed = work[:start] + work[start + length:]
        m = len(removed)
        hi = min(w, m)
        idx = rng.randrange(0, hi + 1)
        for _ in range(5):
            if abs(idx - start) >= 2:
                break
            idx = rng.randrange(0, hi + 1)
        if rng.random() < 0.5:
            seg = seg[::-1]
        new = removed[:idx] + seg + removed[idx:]
        work = new
        for p in (start - 1, start, start + length - 1, start + length, idx - 1, idx, idx + length - 1, idx + length):
            changed.append(work[p % len(work)])
    else:
        if w < 4:
            return _perturb(route, rng, d)
        cuts = sorted(rng.sample(range(1, w + 1), 3))
        a = cuts[0]
        b = cuts[1]
        cc = cuts[2]
        new = work[:a] + work[b:cc] + work[a:b] + work[cc:]
        for p in (a - 1, a, b - 1, b, cc - 1, cc):
            changed.append(work[p % len(work)])
        work = new
    if base:
        work = work[-base:] + work[:-base]
    route[:] = work
    return _unique_nodes(changed, n)


def _kick_trial(trial, rng, nonimprove, use_local, n, d=None):
    limit = 2 * max(40, n // 2)
    strength = 1 if nonimprove <= limit else 2
    changed = []
    for _ in range(strength):
        if use_local:
            changed = _localized_kick(trial, rng, d) or changed
        else:
            changed = _perturb(trial, rng, d) or changed
    return changed


def _accept_trial(trial, trial_len, cur, cur_len, best, best_len, eps):
    tol = 1e-9 * max(1.0, abs(cur_len))
    if trial_len <= cur_len + tol:
        cur = trial
        cur_len = trial_len
    if trial_len < best_len - eps:
        best = list(trial)
        best_len = trial_len
    return cur, cur_len, best, best_len


def solve(instance, time_limit_s, seed, *, initial_solution=None, observer=None):
    start_time = time.monotonic()
    limit = float(time_limit_s)
    if limit < 0.0:
        limit = 0.0
    reserve = max(0.05, 0.03 * limit)
    deadline = start_time + max(0.0, limit - reserve)
    d = instance['distance_matrix']
    n = len(d)
    route = None
    if initial_solution is not None and len(initial_solution) == n:
        cand = list(initial_solution)
        seen = [False] * n
        ok = True
        for x in cand:
            if x < 0 or x >= n or seen[x]:
                ok = False
                break
            seen[x] = True
        if ok:
            route = cand
    if route is None:
        if n <= 1:
            route = list(range(n))
        else:
            route = _construct_nearest_neighbor(instance)
    if observer is not None:
        observer(list(route))
    if n <= 4 or limit < 2.0:
        rng0 = random.Random(seed)
        best0 = _continue_search(instance, route, deadline, observer, rng0, limit)
        return {'solution': best0}

    state = {'best': list(route), 'len': _tour_length(route, d)}

    def report(cand):
        if cand is None:
            return
        cl = _tour_length(cand, d)
        if cl < state['len'] - 1e-12:
            state['best'] = list(cand)
            state['len'] = cl
            if observer is not None:
                observer(list(state['best']))

    span = deadline - time.monotonic()
    if span <= 0.0:
        return {'solution': state['best']}
    chains = 5 if span > 12.0 else 3
    share = 0.55 * span / chains
    elites = []
    base_seed = int(seed) % (2 ** 31 - 1)
    for k in range(chains):
        now = time.monotonic()
        if deadline - now < 0.4:
            break
        cdl = min(deadline, now + share)
        rng = random.Random((base_seed * 1000003 + 7919 * k + 104729) % 2147483647)
        if k == 0:
            start_route = list(route)
        elif (k % 2) == 1:
            start_route = _randomized_greedy(instance, rng)
        else:
            start_route = _greedy_insertion(instance, rng)
        got = _continue_search(instance, start_route, cdl, report, rng, limit, end_reserve=0.02, polish=False)
        report(got)
        elites.append(list(got))
        if observer is not None:
            observer(list(state['best']))
    _recombine_chains(instance, elites, deadline, report, limit, base_seed)
    now = time.monotonic()
    if deadline - now > 0.2:
        prng = random.Random((base_seed * 15485863 + 977) % 2147483647)
        _continue_search(instance, list(state['best']), deadline, report, prng, limit)
    if observer is not None:
        observer(list(state['best']))
    return {'solution': state['best']}


def _tour_length(route, d):
    n = len(route)
    if n <= 1:
        return 0.0
    total = 0.0
    prev = route[-1]
    for cur in route:
        total += d[prev][cur]
        prev = cur
    return total


def _greedy_insertion(instance, rng):
    d = instance['distance_matrix']
    n = len(d)
    if n <= 1:
        return list(range(n))
    if n == 2:
        return [0, 1]
    first = rng.randrange(n)
    row = d[first]
    second = min((j for j in range(n) if j != first), key=lambda j: (row[j], j))
    route = [first, second]
    inside = [False] * n
    inside[first] = True
    inside[second] = True
    remaining = n - 2
    while remaining > 0:
        m = len(route)
        cands = []
        tries = 0
        limit_tries = 6 * n
        while len(cands) < 6 and tries < limit_tries:
            v = rng.randrange(n)
            tries += 1
            if not inside[v] and v not in cands:
                cands.append(v)
        if not cands:
            for v in range(n):
                if not inside[v]:
                    cands.append(v)
                    break
        best = None
        for v in cands:
            rv = d[v]
            for p in range(m):
                a = route[p]
                b = route[(p + 1) % m]
                delta = rv[a] + rv[b] - d[a][b]
                if best is None or delta < best[0]:
                    best = (delta, p, v)
        route.insert(best[1] + 1, best[2])
        inside[best[2]] = True
        remaining -= 1
    return route


def _randomized_greedy(instance, rng):
    d = instance['distance_matrix']
    n = len(d)
    if n <= 1:
        return list(range(n))
    route = [0]
    unvisited = set(range(1, n))
    while unvisited:
        last = route[-1]
        row = d[last]
        nearest = heapq.nsmallest(3, unvisited, key=lambda j: row[j])
        nxt = nearest[rng.randrange(len(nearest))]
        route.append(nxt)
        unvisited.remove(nxt)
    return route


def _recombine_chains(instance, elites, deadline, report, limit, base_seed):
    d = instance['distance_matrix']
    uniq = []
    for e in elites:
        if e not in uniq:
            uniq.append(e)
    uniq.sort(key=lambda t: _tour_length(t, d))
    if len(uniq) < 2:
        return
    merged = _dpx(uniq[0], uniq[1], d)
    now = time.monotonic()
    if merged is None or deadline - now <= 1.0:
        return
    mrng = random.Random((base_seed * 7717 + 31337) % 2147483647)
    mdl = min(deadline, now + 0.22 * (deadline - now))
    got = _continue_search(instance, merged, mdl, report, mrng, limit, end_reserve=0.02, polish=False)
    report(got)


def _dpx(t1, t2, d):
    n = len(t1)
    if len(t2) != n or n < 8:
        return None
    if len(set(t1)) != n or len(set(t2)) != n:
        return None
    e1 = set()
    for i in range(n):
        a = t1[i]
        b = t1[(i + 1) % n]
        if a > b:
            a, b = b, a
        e1.add((a, b))
    e2 = set()
    for i in range(n):
        a = t2[i]
        b = t2[(i + 1) % n]
        if a > b:
            a, b = b, a
        e2.add((a, b))
    common = e1 & e2
    if not common:
        return None
    adj = [[] for _ in range(n)]
    for (a, b) in common:
        adj[a].append(b)
        adj[b].append(a)
    visited = [False] * n
    comps = []
    for s in range(n):
        if visited[s] or not adj[s]:
            continue
        path = [s]
        visited[s] = True
        for direction in (0, 1):
            cur = s
            prev = -1
            while True:
                nxt = -1
                for v in adj[cur]:
                    if v != prev and not visited[v]:
                        nxt = v
                        break
                if nxt < 0:
                    break
                if direction == 0:
                    path.append(nxt)
                else:
                    path.insert(0, nxt)
                visited[nxt] = True
                prev = cur
                cur = nxt
        comps.append(path)
    for v in range(n):
        if not visited[v]:
            comps.append([v])
            visited[v] = True
    if len(comps) < 2:
        return None
    comps.sort(key=lambda c: -len(c))
    tour = list(comps[0])
    used = [False] * len(comps)
    used[0] = True
    while len(tour) < n:
        tail = tour[-1]
        best = None
        for k in range(1, len(comps)):
            if used[k]:
                continue
            c = comps[k]
            val = d[tail][c[0]]
            if best is None or val < best[0]:
                best = (val, k, c)
            val2 = d[tail][c[-1]]
            if val2 < best[0]:
                best = (val2, k, c[::-1])
        if best is None:
            return None
        tour.extend(best[2])
        used[best[1]] = True
    if len(tour) != n or len(set(tour)) != n:
        return None
    return tour


def _terminal_polish(route, instance, deadline, rng, eps):
    n = len(route)
    d = instance['distance_matrix']
    best_route = list(route)
    best_len = _tour_length(best_route, d)
    if n < 4:
        return best_route, best_len
    now = time.monotonic()
    if now >= deadline - 0.20:
        return best_route, best_len
    remaining = deadline - now
    if remaining <= 0.20:
        return best_route, best_len

    def _compute_focus(cur_route):
        weights = _edge_weights(cur_route, d)
        m = max(4, n // 6)
        if m > n:
            m = n
        pairs = heapq.nlargest(m, ((weights[p], p) for p in range(n)))
        focus = set()
        for _, p in pairs:
            for off in (-2, -1, 0, 1, 2):
                focus.add(cur_route[(p + off) % n])
        return focus

    def _build_mixed(cur_route, build_deadline, focus):
        k_focus = min(n - 1, 60)
        k_other = min(n - 1, 30)
        cand = [[] for _ in range(n)]
        for i in range(n):
            if time.monotonic() >= build_deadline:
                break
            k = k_focus if i in focus else k_other
            if k <= 0:
                continue
            row = d[i]
            nearest = heapq.nsmallest(k + 1, range(n), key=lambda j: (row[j], j))
            lst = []
            for v in nearest:
                if v != i:
                    lst.append(v)
                    if len(lst) >= k:
                        break
            cand[i] = lst
        for i in range(n):
            if time.monotonic() >= build_deadline:
                break
            k = k_focus if i in focus else k_other
            base = cand[i]
            if not base:
                continue
            need = k - len(base)
            if need <= 0:
                continue
            seen = set(base)
            seen.add(i)
            extra = []
            for c in base[:8]:
                for v in cand[c]:
                    if v not in seen:
                        seen.add(v)
                        extra.append(v)
                        if len(extra) >= need:
                            break
                if len(extra) >= need:
                    break
            if extra:
                cand[i] = base + extra
        return cand

    focus = _compute_focus(best_route)
    rebuild_count = 1
    build_deadline = min(deadline, time.monotonic() + 0.25 * max(0.0, deadline - time.monotonic()))
    cand = _build_mixed(best_route, build_deadline, focus)
    pass_deadline = min(deadline, time.monotonic() + 0.40 * max(0.0, deadline - time.monotonic()))
    if time.monotonic() < pass_deadline:
        trial = list(best_route)
        pos = [0] * n
        for idx, node in enumerate(trial):
            pos[node] = idx
        trial, pos = _local_search(trial, pos, d, cand, pass_deadline, rng, eps)
        trial_len = _tour_length(trial, d)
        if trial_len < best_len - 1e-12:
            best_route = trial
            best_len = trial_len
            focus = _compute_focus(best_route)
            now = time.monotonic()
            if rebuild_count < 2 and now < deadline - 0.30 and deadline - now > 0.25:
                bd = min(deadline, now + 0.15 * (deadline - now))
                new_cand = _build_mixed(best_route, bd, focus)
                if time.monotonic() < bd:
                    cand = new_cand
                    rebuild_count += 1

    rounds = 0
    while rounds < 4:
        now = time.monotonic()
        if now >= deadline - 0.30:
            break
        if deadline - now < 0.25:
            break
        round_deadline = min(deadline, now + max(0.20, 0.30 * (deadline - now)))
        trial = list(best_route)
        _perturb(trial, rng, d)
        tpos = [0] * n
        for idx, node in enumerate(trial):
            tpos[node] = idx
        trial, tpos = _local_search(trial, tpos, d, cand, round_deadline, rng, eps)
        trial_len = _tour_length(trial, d)
        if trial_len < best_len - 1e-12:
            best_route = trial
            best_len = trial_len
            focus = _compute_focus(best_route)
            now = time.monotonic()
            if rebuild_count < 2 and now < deadline - 0.30 and deadline - now > 0.25:
                bd = min(deadline, now + 0.10 * (deadline - now))
                new_cand = _build_mixed(best_route, bd, focus)
                if time.monotonic() < bd:
                    cand = new_cand
                    rebuild_count += 1
        rounds += 1
    return best_route, best_len


def _continue_search(instance, route, deadline, observer, rng, limit, end_reserve=None, polish=True):
    n = len(route)
    if n <= 1:
        return route
    d = instance['distance_matrix']
    if time.monotonic() >= deadline:
        return route
    cand = _make_candidates(instance, deadline)
    pos = [0] * n
    for idx, node in enumerate(route):
        pos[node] = idx
    eps = 1e-12
    route, pos = _local_search(route, pos, d, cand, deadline, rng, eps)
    best = list(route)
    best_len = _tour_length(best, d)
    cur = list(route)
    cur_len = best_len
    nonimprove = 0
    extra_perturb = False
    force_restart = False
    if observer is not None:
        observer(list(best))
    end_reserve = max(0.8, 0.07 * limit) if end_reserve is None else end_reserve
    polished = not polish
    min_iter_time = max(0.10, 0.01 * limit)
    restart_prob = 0.08
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= deadline - end_reserve:
            if not polished:
                trial_pol, trial_len = _terminal_polish(best, instance, deadline, rng, eps)
                if trial_len < best_len - 1e-12:
                    best = trial_pol
                    best_len = trial_len
                    cur = list(best)
                    cur_len = best_len
                    pos = [0] * n
                    for idx, node in enumerate(best):
                        pos[node] = idx
                polished = True
                if observer is not None:
                    observer(list(best))
            break
        if deadline - now < min_iter_time:
            if not polished:
                trial_pol, trial_len = _terminal_polish(best, instance, deadline, rng, eps)
                if trial_len < best_len - 1e-12:
                    best = trial_pol
                    best_len = trial_len
                    cur = list(best)
                    cur_len = best_len
                    pos = [0] * n
                    for idx, node in enumerate(best):
                        pos[node] = idx
                polished = True
                if observer is not None:
                    observer(list(best))
            break
        restart_threshold = max(40, n // 2)
        use_restart = force_restart or nonimprove > restart_threshold
        force_restart = False
        if not use_restart and rng.random() < restart_prob:
            use_restart = True
        if use_restart:
            if rng.random() < 0.5:
                trial = _randomized_greedy(instance, rng)
            else:
                trial = list(best)
                for _ in range(3):
                    _perturb(trial, rng, d)
            if extra_perturb:
                _perturb(trial, rng, d)
                extra_perturb = False
            tpos = [0] * n
            for idx, node in enumerate(trial):
                tpos[node] = idx
            trial, tpos = _local_search(trial, tpos, d, cand, deadline, rng, eps)
            trial_len = _tour_length(trial, d)
            cur = trial
            cur_len = trial_len
            if trial_len < best_len - 1e-12:
                best = list(trial)
                best_len = trial_len
                nonimprove = 0
            else:
                nonimprove += 1
            if observer is not None:
                observer(list(best))
        else:
            if rng.random() < 0.80:
                base = cur
                use_local = True
            else:
                base = best
                use_local = False
            trial = list(base)
            if extra_perturb:
                _perturb(trial, rng, d)
                extra_perturb = False
            changed = _kick_trial(trial, rng, nonimprove, use_local, n, d)
            tpos = [0] * n
            for idx, node in enumerate(trial):
                tpos[node] = idx
            init = changed if use_local else None
            trial, tpos = _local_search(trial, tpos, d, cand, deadline, rng, eps, init)
            trial_len = _tour_length(trial, d)
            old_best_len = best_len
            cur, cur_len, best, best_len = _accept_trial(trial, trial_len, cur, cur_len, best, best_len, eps)
            if best_len < old_best_len - 1e-12:
                nonimprove = 0
            else:
                nonimprove += 1
            if nonimprove > max(30, n // 2):
                cur = list(best)
                cur_len = best_len
                extra_perturb = True
            if observer is not None:
                observer(list(best))
        if nonimprove > max(40, n // 2):
            force_restart = True
    if not polished:
        trial_pol, trial_len = _terminal_polish(best, instance, deadline, rng, eps)
        if trial_len < best_len - 1e-12:
            best = trial_pol
            best_len = trial_len
        if observer is not None:
            observer(list(best))
    return best
