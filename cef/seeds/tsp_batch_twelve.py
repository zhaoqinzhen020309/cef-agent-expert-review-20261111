import time
import random
import heapq

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy is in the runtime contract
    np = None



_DIST_NP = None


def _prepare_distances(instance):
    """Build one float64 numpy view of the matrix for fast neighbour lists.

    Only the k-nearest extraction uses it; the search keeps indexing the
    original sequence, which is faster inside the move loops.
    """
    global _DIST_NP
    _DIST_NP = None
    if np is None:
        return
    try:
        arr = np.asarray(instance['distance_matrix'], dtype=float)
    except Exception:
        return
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        _DIST_NP = arr


def _nearest_lists_np(k):
    """Exact k-nearest lists (ties by node index) via argpartition + lexsort."""
    arr = _DIST_NP
    n = arr.shape[0]
    kk = k + 1
    if kk > n:
        kk = n
    part = np.argpartition(arr, kk - 1, axis=1)[:, :kk]
    rows = np.arange(n)[:, None]
    vals = arr[rows, part]
    order = np.lexsort((part, vals), axis=1)
    part = part[rows, order]
    out = []
    for i in range(n):
        lst = []
        for v in part[i]:
            j = int(v)
            if j != i:
                lst.append(j)
                if len(lst) >= k:
                    break
        out.append(lst)
    return out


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


def _make_candidates(instance, deadline, max_k=30):
    d = instance['distance_matrix']
    n = len(d)
    if n <= 1:
        return []
    k = min(n - 1, max_k)
    if _DIST_NP is not None and _DIST_NP.shape[0] == n and time.monotonic() < deadline:
        try:
            return _nearest_lists_np(k)
        except Exception:
            pass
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
    """Canonical Or-opt generator for one node (same neighbourhood, ~3x cheaper).

    Only segments that *start* at ``node`` are enumerated, so every segment of
    length 1..3 is visited exactly once per queue sweep instead of once per
    contained node (the legacy version re-tested each segment L times and built
    a de-duplicated merged candidate list for every (length, offset) pair).
    The insertion position is derived from the position array rather than a
    linear scan, and the deadline is sampled every 8th candidate.
    """
    n = len(route)
    if n < 4:
        return None
    i = pos[node]
    first = node
    for length in (1, 2, 3, 4, 5):
        if length >= n:
            break
        stop = i + length
        if stop > n:
            continue
        last = route[stop - 1]
        prev = route[i - 1] if i > 0 else route[-1]
        nxt = route[stop] if stop < n else route[0]
        base = d[prev][nxt] - d[prev][first] - d[last][nxt]
        scan = 0
        for clist in (cand[first], cand[last]):
            for c in clist:
                scan += 1
                if (scan & 7) == 0 and time.monotonic() >= deadline:
                    return None
                cpos = pos[c]
                if i <= cpos < stop:
                    continue
                if cpos == i - 1:
                    continue
                if i == 0 and cpos == n - 1:
                    continue
                cnext = route[cpos + 1] if cpos + 1 < n else route[0]
                dc = d[c]
                gain = base - dc[cnext]
                df = gain + dc[first] + d[last][cnext]
                dr = gain + dc[last] + d[first][cnext]
                if df < -eps and dr < -eps:
                    use_rev = dr < df
                elif df < -eps:
                    use_rev = False
                elif dr < -eps:
                    use_rev = True
                else:
                    continue
                idx = cpos if cpos < i else cpos - length
                seg = route[i:stop]
                if use_rev:
                    seg.reverse()
                rest = route[:i] + route[stop:]
                new_route = rest[:idx + 1] + seg + rest[idx + 1:]
                route[:] = new_route
                j = idx + 1
                lo = i if i < j else j
                hi1 = stop - 1
                hi2 = j + length - 1
                hi = hi1 if hi1 > hi2 else hi2
                k = lo
                while k <= hi:
                    pos[new_route[k]] = k
                    k += 1
                affected = [prev, nxt, c, cnext, first, last]
                return route, pos, affected
    return None


def _reseed_nodes(changed, route, pos, cand, n):
    """Nodes whose move opportunities may have changed after a kick.

    A kick only rewrites O(1) edges, so every newly improving 2-opt / Or-opt
    move has to touch one of the affected nodes.  Seeding the descent queue
    with those nodes (plus their tour neighbours) therefore repairs the kick
    while keeping the incumbent a local optimum of the full neighbourhood --
    the standard don't-look-bit argument -- instead of re-scanning all n nodes.
    """
    out = []
    seen = [False] * n
    for v in changed:
        if v < 0 or v >= n:
            continue
        if not seen[v]:
            seen[v] = True
            out.append(v)
        p = pos[v]
        u = route[p - 1]
        if not seen[u]:
            seen[u] = True
            out.append(u)
        u = route[p + 1] if p + 1 < n else route[0]
        if not seen[u]:
            seen[u] = True
            out.append(u)
    return out


def _local_search(route, pos, d, cand, deadline, rng, eps, seed=None):
    n = len(route)
    if n < 4:
        return route, pos
    if seed is None:
        queue = list(range(n))
        in_queue = [True] * n
    else:
        queue = []
        in_queue = [False] * n
        for v in seed:
            if 0 <= v < n and not in_queue[v]:
                in_queue[v] = True
                queue.append(v)
        if not queue:
            return route, pos
    rng.shuffle(queue)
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
            changed.extend(_localized_kick(trial, rng, d))
        else:
            changed.extend(_perturb(trial, rng, d))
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
    reserve = max(0.02, 0.02 * limit)
    deadline = start_time + max(0.0, limit - reserve)
    d = instance['distance_matrix']
    n = len(d)
    _prepare_distances(instance)
    if initial_solution is None:
        if n <= 1:
            route = list(range(n))
        else:
            route = _construct_nearest_neighbor(instance)
    else:
        route = list(initial_solution)
        if len(route) != n:
            route = list(range(n))
        else:
            seen = [False] * n
            ok = True
            for x in route:
                if x < 0 or x >= n or seen[x]:
                    ok = False
                    break
                seen[x] = True
            if not ok:
                route = list(range(n))
    if observer is not None:
        observer(list(route))
    rng = random.Random(seed)
    open_rng = random.Random(seed)
    if n >= 500 and _DIST_NP is not None:
        truncated = min(deadline, start_time + limit * ORIGINAL_FRACTION)
        route = _continue_search(instance, route, truncated, observer, rng, limit * ORIGINAL_FRACTION, open_rng)
        route = _batch_ils(route, instance, deadline - 0.15, seed, observer)
    else:
        route = _continue_search(instance, route, deadline, observer, rng, limit, open_rng)
    return {'solution': route}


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


def _lk_chain(route, pos, d, cand, deadline, tol=0.01, maxdepth=10, budget=1200, eps=1e-12):
    """Depth-limited sequential 2-opt exchange chain (LK style), plateau tolerant.

    The tour is rotated so that t1 sits at position 0 and the node adjacent to
    t1 on the side of the exchange at position 1.  One level removes the edges
    (t1, active) and (t3, t4) and adds (active, t3) and (t1, t4), which keeps a
    Hamiltonian cycle and moves the exchange front to t4 next to t1.  Chains are
    expanded best-first and pruned when the partial gain (closing edge excluded)
    drops below -tol, so near-equal edge lengths (the flat landscape of the hard
    instances) do not cut the chain off.  A chain is applied only when the whole
    resulting tour is strictly shorter.  Returns True when the tour improved.
    """
    n = len(route)
    if n < 8 or n > 400:
        return False
    L = _tour_length(route, d)
    improved = False
    for idx in range(n):
        if time.monotonic() >= deadline:
            break
        i1 = pos[idx]
        R = route[i1:] + route[:i1]
        posR = [0] * n
        for k in range(n):
            posR[R[k]] = k
        t1 = R[0]
        L0 = L
        best = None
        count = 0
        heap = [(0.0, count, R, posR, L0, 0)]
        nodes = 0
        while heap and nodes < budget:
            nodes += 1
            if (nodes & 31) == 0 and time.monotonic() >= deadline:
                break
            negpg, _, Rc, posc, Lc, depth = heapq.heappop(heap)
            if depth >= maxdepth:
                continue
            active = Rc[1]
            row_active = d[active]
            row_t1 = d[t1]
            base = row_active[t1]
            for t3 in cand[active]:
                j = posc[t3]
                if j < 3:
                    continue
                t4 = Rc[j - 1]
                if t4 == active:
                    continue
                delta = row_active[t3] + row_t1[t4] - base - d[t3][t4]
                newL = Lc + delta
                pg_new = L0 - newL + row_t1[t4]
                if pg_new <= -tol:
                    continue
                newR = Rc[:1] + Rc[1:j][::-1] + Rc[j:]
                if newL < L0 - eps:
                    if best is None or newL < best[0]:
                        best = (newL, newR)
                posR2 = [0] * n
                for kk in range(n):
                    posR2[newR[kk]] = kk
                count += 1
                heapq.heappush(heap, (-pg_new, count, newR, posR2, newL, depth + 1))
        if best is not None:
            route[:] = best[1]
            for kk in range(n):
                pos[route[kk]] = kk
            L = best[0]
            improved = True
    return improved


def _terminal_polish_legacy(route, instance, deadline, rng, eps):
    n = len(route)
    d = instance['distance_matrix']
    best_route = list(route)
    best_len = _tour_length(best_route, d)
    if n < 4:
        return best_route, best_len
    now = time.monotonic()
    if now >= deadline - 0.5:
        return best_route, best_len
    remaining = deadline - now
    if remaining <= 0.5:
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
        if _DIST_NP is not None and _DIST_NP.shape[0] == n and time.monotonic() < build_deadline:
            try:
                wide = _nearest_lists_np(k_focus)
                narrow = _nearest_lists_np(k_other) if k_other != k_focus else wide
                mixed = []
                for i in range(n):
                    mixed.append(wide[i] if i in focus else narrow[i])
                return mixed
            except Exception:
                pass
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
    while rounds < 3:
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


def _full_descent(route, d, deadline, rng):
    """Unrestricted 2-opt + Or-opt(<=3) descent over ALL pairs/positions.

    The legacy descent only scans candidate lists, so the local optima it
    reaches are candidate-restricted.  At n<=260 a full best-improvement pass
    costs ~5k distance lookups (2-opt) plus ~30k (Or-opt), i.e. tens of
    milliseconds, which makes an unrestricted descent affordable once per
    kicked tour.  Strict improvement only, deadline checked between passes.
    """
    n = len(route)
    if n < 4:
        return route
    eps = 1e-12
    rounds = 0
    while rounds < 80:
        rounds += 1
        if time.monotonic() >= deadline:
            break
        moved = False
        i = 0
        while i < n - 1:
            a = route[i]
            b = route[i + 1]
            row = d[a]
            dab = row[b]
            bd = 0.0
            bj = -1
            jmax = n if i > 0 else n - 1
            j = i + 2
            while j < jmax:
                c = route[j]
                e = route[j + 1] if j + 1 < n else route[0]
                dl = row[c] + d[b][e] - dab - d[c][e]
                if dl < bd - eps:
                    bd = dl
                    bj = j
                j += 1
            if bj > 0:
                l = i + 1
                r = bj
                while l < r:
                    route[l], route[r] = route[r], route[l]
                    l += 1
                    r -= 1
                moved = True
            i += 1
        or_moved = False
        if time.monotonic() < deadline:
            for L in (1, 2, 3):
                if or_moved:
                    break
                for ii in range(0, n - L + 1):
                    first = route[ii]
                    last = route[ii + L - 1]
                    prev = route[ii - 1] if ii > 0 else route[-1]
                    nxt = route[ii + L] if ii + L < n else route[0]
                    base = d[prev][nxt] - d[prev][first] - d[last][nxt]
                    seg = route[ii:ii + L]
                    rest = route[:ii] + route[ii + L:]
                    m = n - L
                    bestd = 0.0
                    barg = None
                    for pp in range(m + 1):
                        u = rest[pp - 1] if pp > 0 else rest[-1]
                        v = rest[pp] if pp < m else rest[0]
                        c0 = d[u][v]
                        df = base + d[u][first] + d[last][v] - c0
                        if df < bestd - eps:
                            bestd = df
                            barg = (pp, False)
                        dr = base + d[u][last] + d[first][v] - c0
                        if dr < bestd - eps:
                            bestd = dr
                            barg = (pp, True)
                    if barg is not None:
                        pp, rev = barg
                        seg2 = seg[::-1] if rev else seg
                        route[:] = rest[:pp] + seg2 + rest[pp:]
                        or_moved = True
                        break
        if not moved and not or_moved:
            break
    return route

def _final_ils(route, d, deadline, rng):
    """Iterated double-bridge / string ruin-and-recreate polished by the
    unrestricted descent.  The incumbent is only ever replaced by a strictly
    shorter tour, so this phase cannot regress an already optimal tour."""
    best = list(route)
    best_len = _tour_length(best, d)
    n = len(best)
    if n < 8 or n > 260:
        return best, best_len
    rounds = 0
    while rounds < 20000:
        rounds += 1
        if time.monotonic() >= deadline - 0.005:
            break
        trial = list(best)
        if rng.random() < 0.45:
            cuts = sorted(rng.sample(range(1, n), 3))
            a = cuts[0]
            b = cuts[1]
            c = cuts[2]
            trial = trial[:a] + trial[b:c] + trial[a:b] + trial[c:]
        else:
            upper = min(24, n - 4)
            if upper < 6:
                upper = 6
            L = rng.randrange(6, upper + 1)
            start = rng.randrange(n)
            removed = set()
            idx = start
            while len(removed) < L:
                removed.add(trial[idx % n])
                idx += 1
            rest = [x for x in trial if x not in removed]
            rem = [x for x in trial if x in removed]
            k = len(rem) - 1
            while k > 0:
                j = rng.randrange(k + 1)
                rem[k], rem[j] = rem[j], rem[k]
                k -= 1
            for x in rem:
                m = len(rest)
                bd = None
                bp = 0
                for pp in range(m + 1):
                    if rng.random() < 0.02:
                        continue
                    u = rest[pp - 1] if pp > 0 else rest[-1]
                    v = rest[pp] if pp < m else rest[0]
                    dv = d[u][x] + d[x][v] - d[u][v]
                    if bd is None or dv < bd:
                        bd = dv
                        bp = pp
                rest.insert(bp, x)
            trial = rest
        trial = _full_descent(trial, d, deadline, rng)
        tl = _tour_length(trial, d)
        if tl < best_len - 1e-12:
            best = trial
            best_len = tl
    return best, best_len

def _terminal_polish(route, instance, deadline, rng, eps):
    """Legacy mixed-candidate polish (first 55% of the reserved window) followed
    by the unrestricted-descent ILS on whatever is left of the window."""
    n = len(route)
    d = instance['distance_matrix']
    now = time.monotonic()
    if now >= deadline - 0.30 or deadline - now < 0.45 or n < 4 or n > 260:
        return _terminal_polish_legacy(route, instance, deadline, rng, eps)
    mid = now + 0.55 * (deadline - now)
    best_route, best_len = _terminal_polish_legacy(route, instance, mid, rng, eps)
    if time.monotonic() < deadline - 0.02:
        r2, l2 = _final_ils(best_route, d, deadline, rng)
        if l2 < best_len - 1e-12:
            best_route = r2
            best_len = l2
    return best_route, best_len


def _valid_perm(t, n):
    if len(t) != n:
        return False
    seen = [False] * n
    for x in t:
        if x < 0 or x >= n or seen[x]:
            return False
        seen[x] = True
    return True


def _recombine(A, B, d, n):
    """Edge-assembly recombination of two tours: union of both edge sets is
    assembled greedily by ascending edge length under degree<=2 / no-subtour
    constraints, remaining path ends are patched greedily, and the assembled
    graph is walked into a permutation (validated by the caller)."""
    edges = set()
    for t in (A, B):
        for i in range(n):
            u = t[i]
            v = t[(i + 1) % n]
            if u > v:
                u, v = v, u
            edges.add((u, v))
    order = sorted(edges, key=lambda e: (d[e[0]][e[1]], e[0], e[1]))
    deg = [0] * n
    par = list(range(n))
    adj = [[] for _ in range(n)]

    def _find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for u, v in order:
        if deg[u] >= 2 or deg[v] >= 2:
            continue
        ru = _find(u)
        rv = _find(v)
        if ru == rv:
            continue
        par[ru] = rv
        adj[u].append(v)
        adj[v].append(u)
        deg[u] += 1
        deg[v] += 1
    guard = 0
    while guard < 2 * n:
        guard += 1
        ends = []
        for v in range(n):
            if deg[v] < 2:
                ends.append(v)
        if len(ends) < 2:
            break
        u = ends[0]
        pick = None
        for v in ends[1:]:
            if _find(u) == _find(v):
                continue
            dv = d[u][v]
            if pick is None or dv < pick[0]:
                pick = (dv, v)
        if pick is None:
            v = ends[1]
        else:
            v = pick[1]
        par[_find(u)] = _find(v)
        adj[u].append(v)
        adj[v].append(u)
        deg[u] += 1
        deg[v] += 1
    tour = [0]
    seen = [False] * n
    seen[0] = True
    cur = 0
    prev = -1
    while len(tour) < n:
        nxt = -1
        for x in adj[cur]:
            if x != prev and not seen[x]:
                nxt = x
                break
        if nxt < 0:
            bestd = None
            for x in range(n):
                if not seen[x]:
                    dd = d[cur][x]
                    if bestd is None or dd < bestd[0]:
                        bestd = (dd, x)
            if bestd is None:
                break
            nxt = bestd[1]
        tour.append(nxt)
        seen[nxt] = True
        prev = cur
        cur = nxt
    if len(tour) < n:
        for x in range(n):
            if not seen[x]:
                tour.append(x)
                seen[x] = True
    return tour


def _diversify_burst(instance, best, best_len, d, n, cand, burst_deadline, rng, eps):
    """One bounded diversification burst: randomized-greedy restart / edge
    recombination of two elite tours, legacy descent with a 20% sub-budget,
    LK-chain polish with the rest, elite pool of size <= 4, incumbent kept."""
    if n < 8 or n > 400:
        return best, best_len
    elite = [(best_len, list(best))]
    while time.monotonic() < burst_deadline:
        style = rng.random()
        if style < 0.45 or len(elite) < 2:
            trial = _randomized_greedy(instance, rng)
        else:
            k = rng.randrange(len(elite))
            m = rng.randrange(len(elite))
            if k == m:
                m = (m + 1) % len(elite)
            trial = _recombine(elite[k][1], elite[m][1], d, n)
            if not _valid_perm(trial, n):
                trial = _randomized_greedy(instance, rng)
        if not _valid_perm(trial, n):
            trial = list(best)
        pos = [0] * n
        for i2 in range(n):
            pos[trial[i2]] = i2
        left = burst_deadline - time.monotonic()
        sub_deadline = time.monotonic() + max(0.02, 0.20 * left)
        trial, pos = _local_search(trial, pos, d, cand, sub_deadline, rng, eps)
        _lk_chain(trial, pos, d, cand, burst_deadline, tol=0.01, maxdepth=8, budget=300, eps=eps)
        l = _tour_length(trial, d)
        elite.append((l, list(trial)))
        elite.sort(key=lambda e: e[0])
        if len(elite) > 4:
            del elite[4:]
        if l < best_len - 1e-12:
            best = list(trial)
            best_len = l
    pos = [0] * n
    for i2 in range(n):
        pos[best[i2]] = i2
    b = list(best)
    _lk_chain(b, pos, d, cand, burst_deadline + 0.05, tol=0.01, maxdepth=10, budget=600, eps=eps)
    lb = _tour_length(b, d)
    if lb < best_len - 1e-12:
        best = b
        best_len = lb
    return best, best_len



def _opening_phase(instance, route, pos, d, cand, deadline, rng, limit, eps):
    """First descent followed by monotone widening sweeps.

    The first call is the plain candidate descent (same lists, same queue
    order), so the reference opening tour is reproduced exactly.  The faster
    neighbour construction then pays for one or two additional full sweeps on
    wider candidate sets; every move is a strict improvement, so the phase can
    only shorten the opening tour, and the iterated search still receives
    nearly the whole budget.
    """
    n = len(route)
    if n < 4:
        return route, pos
    start = time.monotonic()
    if start >= deadline:
        return route, pos
    route, pos = _local_search(route, pos, d, cand, deadline, rng, eps)
    sweep_stop = start + 0.010 * limit
    if sweep_stop > start + 1.20:
        sweep_stop = start + 1.20
    if sweep_stop > deadline:
        sweep_stop = deadline
    widen_rng = random.Random(7)
    for wide_k in (45, 90):
        if time.monotonic() >= sweep_stop:
            break
        kk = wide_k
        if kk > n - 1:
            kk = n - 1
        wide = _make_candidates(instance, sweep_stop, max_k=kk)
        if time.monotonic() >= sweep_stop:
            break
        route, pos = _local_search(route, pos, d, wide, sweep_stop, widen_rng, eps,
                                   seed=list(range(n)))
    return route, pos


def _continue_search(instance, route, deadline, observer, rng, limit, open_rng=None):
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
    if open_rng is None:
        open_rng = random.Random(0)
    route, pos = _opening_phase(instance, route, pos, d, cand, deadline, open_rng, limit, eps)
    best = list(route)
    best_len = _tour_length(best, d)
    cur = list(route)
    cur_len = best_len
    nonimprove = 0
    extra_perturb = False
    force_restart = False
    if observer is not None:
        observer(list(best))
    end_reserve = max(3.0, 0.10 * limit)
    polished = False
    min_iter_time = max(0.25, 0.02 * limit)
    stall_threshold = max(8.0, 0.15 * limit)
    burst_budget = max(3.0, 0.10 * limit)
    last_improve = time.monotonic()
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
        if now - last_improve >= stall_threshold:
            burst_deadline = min(deadline - end_reserve - 0.05, now + burst_budget)
            if burst_deadline - now >= 1.0:
                best, best_len = _diversify_burst(instance, best, best_len, d, n, cand, burst_deadline, rng, eps)
                cur = list(best)
                cur_len = best_len
                nonimprove = 0
                force_restart = False
                extra_perturb = False
                last_improve = time.monotonic()
                if observer is not None:
                    observer(list(best))
                continue
        restart_threshold = max(40, n // 2)
        use_restart = force_restart or nonimprove > restart_threshold
        force_restart = False
        if not use_restart and rng.random() >= 0.70:
            use_restart = True
        if use_restart:
            if rng.random() < 0.5:
                trial = _randomized_greedy(instance, rng)
                seed_nodes = None
            else:
                trial = list(best)
                seed_nodes = []
                for _ in range(3):
                    seed_nodes.extend(_perturb(trial, rng, d))
            if extra_perturb:
                extra = _perturb(trial, rng, d)
                if seed_nodes is not None:
                    seed_nodes.extend(extra)
                extra_perturb = False
            tpos = [0] * n
            for idx, node in enumerate(trial):
                tpos[node] = idx
            if seed_nodes is not None:
                seed_nodes = _reseed_nodes(seed_nodes, trial, tpos, cand, n)
            trial, tpos = _local_search(trial, tpos, d, cand, deadline, rng, eps,
                                        seed=seed_nodes)
            trial_len = _tour_length(trial, d)
            cur = trial
            cur_len = trial_len
            if trial_len < best_len - 1e-12:
                best = list(trial)
                best_len = trial_len
                nonimprove = 0
                last_improve = time.monotonic()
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
            seed_nodes = []
            if extra_perturb:
                seed_nodes.extend(_perturb(trial, rng, d))
                extra_perturb = False
            seed_nodes.extend(_kick_trial(trial, rng, nonimprove, use_local, n, d))
            tpos = [0] * n
            for idx, node in enumerate(trial):
                tpos[node] = idx
            trial, tpos = _local_search(trial, tpos, d, cand, deadline, rng, eps,
                                        seed=_reseed_nodes(seed_nodes, trial, tpos, cand, n))
            trial_len = _tour_length(trial, d)
            old_best_len = best_len
            cur, cur_len, best, best_len = _accept_trial(trial, trial_len, cur, cur_len, best, best_len, eps)
            if best_len < old_best_len - 1e-12:
                nonimprove = 0
                last_improve = time.monotonic()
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
        bpos = [0] * n
        for idx, node in enumerate(best):
            bpos[node] = idx
        sweep_deadline = time.monotonic() + 0.30 * max(0.0, deadline - time.monotonic())
        best, bpos = _local_search(best, bpos, d, cand, sweep_deadline, rng, eps)
        best_len = _tour_length(best, d)
        trial_pol, trial_len = _terminal_polish(best, instance, deadline, rng, eps)
        if trial_len < best_len - 1e-12:
            best = trial_pol
            best_len = trial_len
        if observer is not None:
            observer(list(best))
    return best

def _fast_neighbors(route, nearest, matrix, moves):
    n = len(route)
    labels = np.asarray(route, dtype=np.int64)
    successor = np.roll(labels, -1)
    positions = np.empty(n, dtype=np.int64)
    positions[labels] = np.arange(n)
    jump = nearest[labels]
    to = positions[jump]
    next_to = successor[to]
    idx = np.arange(n)[:, None]
    a = labels[:, None]
    b = successor[:, None]
    edge = matrix[labels, successor]
    scores = matrix[a, jump] + matrix[b, next_to] - edge[:, None] - edge[to]
    separation = (to - idx) % n
    scores[(separation < 2) | (separation > n-2)] = np.inf
    item = int(np.argmin(scores))
    i, q = divmod(item, scores.shape[1])
    if scores[i, q] < -1e-10:
        j = int(to[i, q])
        choice = (min(i,j),max(i,j),0,False)
        # Build a nonoverlapping set of reversible segments while the scores
        # from this pass are still available. Individual gains are additive.
        selected = [choice]
        occupied = np.zeros(n,dtype=bool)
        lo,hi = choice[:2]
        occupied[lo:hi+1] = True
        occupied[(hi+1)%n] = True
        ranked = np.argmin(scores,axis=1)
        gains = scores[np.arange(n),ranked]
        for node in np.argsort(gains,kind='stable'):
            if len(selected)>=BATCH_MOVES or gains[node]>=-1e-10:
                break
            neigh = int(to[node,ranked[node]])
            a,b = min(int(node),neigh),max(int(node),neigh)
            if occupied[(b+1)%n] or np.any(occupied[a:b+1]):
                continue
            occupied[a:b+1] = True
            occupied[(b+1)%n] = True
            selected.append((a,b,0,False))
        return selected
    previous = np.roll(labels, 1)
    selected = None
    best = -1e-10
    for k in moves:
        tail = np.roll(labels, 1-k)
        after = np.roll(labels, -k)
        t = tail[:, None]
        base = matrix[previous, after] - matrix[previous, labels] - matrix[tail, after]
        candidate_sets = (jump, nearest[tail]) if TAIL_AWARE and k > 1 else (jump,)
        for candidate in candidate_sets:
            where = positions[candidate]
            following = successor[where]
            separation = (where - idx) % n
            old = base[:, None] - edge[where]
            forward = old + matrix[candidate, a] + matrix[t, following]
            reverse = old + matrix[candidate, t] + matrix[a, following]
            delta = np.minimum(forward, reverse)
            delta[(idx+k > n) | (separation < k) | (separation == n-1)] = np.inf
            item = int(np.argmin(delta))
            i, q = divmod(item, delta.shape[1])
            if delta[i,q] < best:
                best = float(delta[i,q])
                selected = (i, int(where[i,q]), k, bool(reverse[i,q] < forward[i,q]))
    return selected


def _move_relink(route, choice):
    i, j, k, reverse = choice
    if k == 0:
        return route[:i+1] + route[i+1:j+1][::-1] + route[j+1:]
    path = route[i:i+k]
    if reverse:
        path.reverse()
    rest = route[:i] + route[i+k:]
    j = j if j < i else j-k
    return rest[:j+1] + path + rest[j+1:]


def _bridge_candidates(route, d, rng, breadth, nearest=None):
    n = len(route)
    best_cost = None
    selected = None
    if nearest is not None:
        positions = [0] * n
        for i, city in enumerate(route):
            positions[city] = i
    for _ in range(breadth):
        if nearest is None:
            a,b,c,e = sorted(rng.sample(range(1,n),4))
        else:
            anchor = rng.randrange(1, n)
            city = route[anchor]
            choices = rng.sample(range(len(nearest[city])), 3)
            a,b,c,e = sorted([anchor] + [positions[int(nearest[city,q])] for q in choices])
        if a+1 >= b or b+1 >= c or c+1 >= e:
            continue
        old = d[route[a-1]][route[a]] + d[route[b-1]][route[b]] + d[route[c-1]][route[c]] + d[route[e-1]][route[e]]
        new = d[route[a-1]][route[c]] + d[route[e-1]][route[b]] + d[route[c-1]][route[a]] + d[route[b-1]][route[e]]
        cost = new-old
        if best_cost is None or cost < best_cost:
            best_cost = cost
            selected = a,b,c,e
    if selected is None:
        selected = sorted(rng.sample(range(1,n),4))
    a,b,c,e = selected
    return route[:a]+route[c:e]+route[b:c]+route[a:b]+route[e:]


def _batch_ils(route, instance, deadline, seed, observer=None):
    matrix = _DIST_NP
    if matrix is None:
        return route
    n = len(route)
    d = instance['distance_matrix']
    rng = random.Random(seed+101)
    nearest = np.asarray(_nearest_lists_np(24), dtype=np.int64)
    best = route
    best_len = _tour_length(best,d)
    search_nearest = _tree_candidates(matrix, nearest, best_len, deadline)
    current = best
    missed = 0
    while time.monotonic()+.055 < deadline:
        move = _fast_neighbors(current, search_nearest, matrix, (1,2,3))
        if move is not None:
            if isinstance(move,list):
                trial = list(current)
                for a,b,_,_ in move:
                    trial[a+1:b+1] = trial[a+1:b+1][::-1]
            else:
                trial = _move_relink(current,move)
            value = _tour_length(trial,d)
            if value < _tour_length(current,d)-1e-10:
                current = trial
                if value < best_len-1e-10:
                    best,best_len = trial,value
                    if observer is not None:
                        observer(list(best))
                    missed = 0
                continue
        missed += 1
        current = _bridge_candidates(best,d,rng,16 if missed%4 else 3,
                                     nearest if LOCAL_KICK and missed%4 else None)
    return best

ORIGINAL_FRACTION = 0.55
LOCAL_KICK = True
TAIL_AWARE = False

def _build_one_tree(matrix, penalty):
    n = matrix.shape[0]
    used = np.zeros(n,dtype=bool)
    used[0] = True
    used[1] = True
    key = matrix[1,:]+penalty[1]+penalty
    key[:2] = np.inf
    parent = np.full(n,1,dtype=np.int64)
    edges = []
    degrees = np.zeros(n,dtype=np.int64)
    for _ in range(n-2):
        v = int(np.argmin(key))
        u = int(parent[v])
        edges.append((u,v,float(key[v])))
        degrees[u]+=1
        degrees[v]+=1
        used[v]=True
        key[v]=np.inf
        weights = matrix[v,:]+penalty[v]+penalty
        improve = (~used)&(weights<key)
        key[improve]=weights[improve]
        parent[improve]=v
    adj = matrix[0,1:]+penalty[0]+penalty[1:]
    special = np.argsort(adj,kind='stable')[:2]+1
    degrees[0]=2
    for v in special:
        degrees[v]+=1
    score=sum(e[2] for e in edges)+float(np.sum(adj[special-1]))-2*float(np.sum(penalty))
    return edges, special, adj, degrees, score


def _tree_candidates(matrix, conventional, upper, deadline):
    """Mix conventional edges with low one-tree replacement costs."""
    n=matrix.shape[0]
    penalty=np.zeros(n)
    best=None
    best_score=-float('inf')
    for i in range(TREE_STEPS):
        if best is not None and time.monotonic()+.12>=deadline:
            break
        e,s,a,deg,score=_build_one_tree(matrix,penalty)
        if score>best_score:
            best=(e,s,a,penalty.copy())
            best_score=score
        gradient=deg-2
        norm=int(gradient@gradient)
        if norm==0:
            break
        penalty=penalty+max(0.0,upper-score)*gradient/(norm*(2.0+i*.2))
    edges,special,adj,penalty=best
    groups=[[i] for i in range(n)]
    owners=list(range(n))
    bottleneck=np.empty((n,n),dtype=np.float64)
    np.fill_diagonal(bottleneck,0.)
    for a,b,w in sorted(edges,key=lambda v:v[2]):
        ia,ib=owners[a],owners[b]
        A,B=groups[ia],groups[ib]
        bottleneck[np.ix_(A,B)]=w
        bottleneck[np.ix_(B,A)]=w
        for v in B:
            owners[v]=ia
        A.extend(B)
        groups[ib]=[]
    alpha=matrix+penalty[:,None]+penalty[None,:]
    alpha[1:,1:] -= bottleneck[1:,1:]
    alpha[0,1:]=np.maximum(0.,adj-adj[special[1]-1])
    alpha[1:,0]=alpha[0,1:]
    np.fill_diagonal(alpha,np.inf)
    count=conventional.shape[1]
    keep=count//2
    choices=np.empty_like(conventional)
    for a in range(n):
        row=alpha[a]
        top=np.argpartition(row,count-1)[:count]
        order=np.lexsort((top,matrix[a,top],row[top]))
        seen=set(int(v) for v in conventional[a,:keep])
        mixed=list(int(v) for v in conventional[a,:keep])
        for b in top[order]:
            b=int(b)
            if b not in seen:
                mixed.append(b)
                if len(mixed)==count:
                    break
        choices[a]=mixed
    return choices

TREE_STEPS = 8

BATCH_MOVES = 12
