// Exact makefun-diff 1.0.0 drop-in using Exact Sync-Cut Myers (v1 JS baseline).
const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;

function splitLines(text) {
  const len = text.length;
  if (len === 0) return [];
  const lines = [];
  let start = 0;
  let nl = text.indexOf('\n', 0);
  while (nl !== -1) {
    lines.push(text.slice(start, nl + 1));
    start = nl + 1;
    nl = text.indexOf('\n', start);
  }
  if (start < len) lines.push(text.slice(start));
  return lines;
}

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldStr = input.old;
  const newStr = input.new;
  if (oldStr === newStr) {
    const a = splitLines(oldStr);
    return `${FORMAT} old=${a.length} new=${a.length} hunks=0 deleted=0 inserted=0\n`;
  }

  const a = splitLines(oldStr);
  const b = splitLines(newStr);
  const n = a.length;
  const m = b.length;

  let prefix = 0;
  const minNM = n < m ? n : m;
  while (prefix < minNM && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  const maxSuf = minNM - prefix;
  while (suffix < maxSuf && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  const N = n - prefix - suffix;
  const M = m - prefix - suffix;

  // runs: interleaved [kind, count] where 0=KEEP, 1=DEL, 2=INS
  const runs = [];
  if (prefix > 0) runs.push(0, prefix);

  if (N === 0) {
    if (M > 0) runs.push(2, M);
  } else if (M === 0) {
    runs.push(1, N);
  } else {
    // Intern lines in the middle range to dense integer IDs
    const map = new Map();
    const A = new Int32Array(N);
    const B = new Int32Array(M);
    let nextId = 0;
    for (let i = 0; i < N; i++) {
      const s = a[prefix + i];
      let id = map.get(s);
      if (id === undefined) {
        id = nextId++;
        map.set(s, id);
      }
      A[i] = id;
    }
    for (let j = 0; j < M; j++) {
      const s = b[prefix + j];
      let id = map.get(s);
      if (id === undefined) {
        id = nextId++;
        map.set(s, id);
      }
      B[j] = id;
    }

    const lastA = new Int32Array(nextId).fill(-1);
    const lastB = new Int32Array(nextId).fill(-1);
    for (let i = 0; i < N; i++) lastA[A[i]] = i;
    for (let j = 0; j < M; j++) lastB[B[j]] = j;

    const maxEdit = N + M;
    const V = new Int32Array(2 * maxEdit + 5);
    const Vprev = new Int32Array(2 * maxEdit + 5);
    const trace = [];
    const backOps = [];

    const backtrack = (dEnd, kEnd, remN, remM) => {
      backOps.length = 0;
      let k = kEnd;
      for (let d = dEnd; d > 0; d--) {
        const prevV = trace[d - 1];
        const curV = trace[d];
        const lxEnd = curV[(k + d) >> 1];
        const pRem = (k - 1 >= -(d - 1) && k - 1 <= d - 1) ? prevV[(k - 1 + (d - 1)) >> 1] : -1;
        const pAdd = (k + 1 >= -(d - 1) && k + 1 <= d - 1) ? prevV[(k + 1 + (d - 1)) >> 1] : -1;
        const canRem = pRem >= 0 && pRem < remN;
        const canAdd = pAdd >= 0 && pAdd - (k + 1) < remM;
        const byDel = canRem ? pRem + 1 : -1;
        const byIns = canAdd ? pAdd : -1;
        let lxStart, prevK, opKind;
        if (byDel >= byIns) {
          lxStart = byDel;
          prevK = k - 1;
          opKind = 1;
        } else {
          lxStart = byIns;
          prevK = k + 1;
          opKind = 2;
        }
        const snake = lxEnd - lxStart;
        if (snake > 0) backOps.push(0, snake);
        backOps.push(opKind, 1);
        k = prevK;
      }
      const initSnake = trace[0][0];
      if (initSnake > 0) backOps.push(0, initSnake);
      for (let i = backOps.length - 2; i >= 0; i -= 2) {
        runs.push(backOps[i], backOps[i + 1]);
      }
    };

    const checkSync = (xBase, yBase, lxStar, lyStar, kStar, d, off) => {
      for (let k = kStar + 2; k <= d; k += 2) {
        if (V[off + k] >= lxStar) return false;
      }
      for (let k = -d; k < kStar; k += 2) {
        const vx = V[off + k];
        if (vx >= 0 && vx - k >= lyStar) return false;
      }
      for (let k = kStar + 1; k <= d - 1; k += 2) {
        if (Vprev[off + k] >= lxStar) return false;
      }
      for (let k = -(d - 1); k < kStar; k += 2) {
        const vx = Vprev[off + k];
        if (vx >= 0 && vx - k >= lyStar) return false;
      }
      const xStar = xBase + lxStar;
      const yStar = yBase + lyStar;
      let sum = 0;
      for (let j = yStar - 1; j >= yBase; j--) {
        sum += lastA[B[j]] < xStar ? 1 : -1;
        const r = yStar - j;
        const kDist = Math.abs(lxStar - (j - yBase));
        const dMin = d + ((r & 1) === 0 ? 2 : 1);
        const distLB = dMin > kDist ? dMin : kDist;
        if (distLB + sum <= d) return false;
      }
      sum = 0;
      for (let i = xStar - 1; i >= xBase; i--) {
        sum += lastB[A[i]] < yStar ? 1 : -1;
        const r = xStar - i;
        const kDist = Math.abs(lyStar - (i - xBase));
        const dMin = d + ((r & 1) === 0 ? 2 : 1);
        const distLB = dMin > kDist ? dMin : kDist;
        if (distLB + sum <= d) return false;
      }
      return true;
    };

    let x0 = 0;
    let y0 = 0;
    while (x0 < N || y0 < M) {
      let sx = x0;
      let sy = y0;
      while (sx < N && sy < M && A[sx] === B[sy]) {
        sx++;
        sy++;
      }
      if (sx > x0) {
        runs.push(0, sx - x0);
        x0 = sx;
        y0 = sy;
        if (x0 >= N && y0 >= M) break;
      }
      const remN = N - x0;
      const remM = M - y0;
      const off = remN + remM + 2;
      V[off] = 0;
      trace.length = 0;
      trace.push(Int32Array.from([0]));
      let kLo = 0;
      let kHi = 0;
      let hitEdge = false;

      for (let d = 1; d <= remN + remM; d++) {
        for (let k = kLo; k <= kHi; k += 2) Vprev[off + k] = V[off + k];
        const pLo = kLo;
        const pHi = kHi;
        const nLo = pLo - 1 > -d ? pLo - 1 : -d;
        const nHi = pHi + 1 < d ? pHi + 1 : d;
        const snap = new Int32Array(d + 1).fill(-1);
        let newLo = 1e9;
        let newHi = -1e9;
        let bestSum = -1;
        let bestK = 0;
        let bestLx = -1;
        let bestLy = -1;
        let finished = false;

        for (let k = nLo; k <= nHi; k += 2) {
          const pRem = k - 1 >= pLo && k - 1 <= pHi ? Vprev[off + k - 1] : -1;
          const pAdd = k + 1 >= pLo && k + 1 <= pHi ? Vprev[off + k + 1] : -1;
          const canRem = pRem >= 0 && pRem < remN;
          const canAdd = pAdd >= 0 && pAdd - (k + 1) < remM;
          if (!canRem && !canAdd) {
            V[off + k] = -1;
            continue;
          }
          const byDel = canRem ? pRem + 1 : -1;
          const byIns = canAdd ? pAdd : -1;
          let lx = byDel >= byIns ? byDel : byIns;
          let ly = lx - k;
          while (lx < remN && ly < remM && A[x0 + lx] === B[y0 + ly]) {
            lx++;
            ly++;
          }
          V[off + k] = lx;
          snap[(k + d) >> 1] = lx;
          if (k < newLo) newLo = k;
          if (k > newHi) newHi = k;
          if (lx >= remN || ly >= remM) hitEdge = true;
          if (lx >= remN && ly >= remM) {
            trace.push(snap);
            backtrack(d, k, remN, remM);
            x0 = N;
            y0 = M;
            finished = true;
            break;
          }
          const manh = lx + ly;
          if (manh > bestSum) {
            bestSum = manh;
            bestK = k;
            bestLx = lx;
            bestLy = ly;
          }
        }
        if (finished) break;
        trace.push(snap);
        kLo = newLo;
        kHi = newHi;

        if (!hitEdge && bestLx > 0 && bestLy > 0 && checkSync(x0, y0, bestLx, bestLy, bestK, d, off)) {
          backtrack(d, bestK, remN, remM);
          x0 += bestLx;
          y0 += bestLy;
          break;
        }
      }
    }
  }

  if (suffix > 0) runs.push(0, suffix);

  // Coalesce into change runs & hunks
  const chO = [];
  const chP = [];
  const chD = [];
  const chI = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let idx = 0; idx < runs.length; idx += 2) {
    const kind = runs[idx];
    const count = runs[idx + 1];
    if (kind === 0) {
      o += count;
      p += count;
      continue;
    }
    let lastIdx = chO.length - 1;
    if (lastIdx < 0 || chO[lastIdx] + chD[lastIdx] !== o || chP[lastIdx] + chI[lastIdx] !== p) {
      chO.push(o);
      chP.push(p);
      chD.push(0);
      chI.push(0);
      lastIdx = chO.length - 1;
    }
    if (kind === 1) {
      chD[lastIdx] += count;
      o += count;
      deleted += count;
    } else {
      chI[lastIdx] += count;
      p += count;
      inserted += count;
    }
  }

  const numCh = chO.length;
  if (numCh === 0) {
    return `${FORMAT} old=${n} new=${m} hunks=0 deleted=0 inserted=0\n`;
  }

  // Group change runs into hunks (gap <= 6 kept lines)
  const hunkStart = [];
  const hunkEnd = [];
  let hs = 0;
  for (let i = 1; i < numCh; i++) {
    if (chO[i] - (chO[i - 1] + chD[i - 1]) > 2 * CONTEXT) {
      hunkStart.push(hs);
      hunkEnd.push(i);
      hs = i;
    }
  }
  hunkStart.push(hs);
  hunkEnd.push(numCh);

  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunkStart.length} deleted=${deleted} inserted=${inserted}\n`];
  for (let hi = 0; hi < hunkStart.length; hi++) {
    const sIdx = hunkStart[hi];
    const eIdx = hunkEnd[hi];
    const fO = chO[sIdx];
    const fP = chP[sIdx];
    const lIdx = eIdx - 1;
    const lOEnd = chO[lIdx] + chD[lIdx];
    const lPEnd = chP[lIdx] + chI[lIdx];
    const oldStart = fO > CONTEXT ? fO - CONTEXT : 0;
    const newStart = fP - (fO - oldStart);
    const remAfter = n - lOEnd;
    const after = remAfter < CONTEXT ? remAfter : CONTEXT;
    const oldEnd = lOEnd + after;
    const newEnd = lPEnd + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = sIdx; ci < eIdx; ci++) {
      const co = chO[ci];
      const cp = chP[ci];
      const cd = chD[ci];
      const cIns = chI[ci];
      for (; at < co; at++) {
        const line = a[at];
        out.push(line.charCodeAt(line.length - 1) === 10 ? '=' + line : '=' + line + '\n%\n');
      }
      for (let i = 0; i < cd; i++) {
        const line = a[co + i];
        out.push(line.charCodeAt(line.length - 1) === 10 ? '-' + line : '-' + line + '\n%\n');
      }
      for (let i = 0; i < cIns; i++) {
        const line = b[cp + i];
        out.push(line.charCodeAt(line.length - 1) === 10 ? '+' + line : '+' + line + '\n%\n');
      }
      at = co + cd;
    }
    for (; at < oldEnd; at++) {
      const line = a[at];
      out.push(line.charCodeAt(line.length - 1) === 10 ? '=' + line : '=' + line + '\n%\n');
    }
  }
  return out.join('');
}
