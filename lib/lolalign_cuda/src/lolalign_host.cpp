// Host-side parts of the GPU LoL-align: tables computed with the same (g++, FMA-contracting)
// arithmetic as the CPU code, result finalisation and trace formatting.
// Compiled with -O3 -mavx2 -mfma like the Foldseek CPU reference (see CMakeLists.txt).
#include "lolcuda/lolalign_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace lolcuda {

void makeTables(LolTables& t, int maxLen) {
    t.subMin = 1 << 30; t.subMax = -(1 << 30);
    t.m3Min = 1 << 30; t.m3Max = -(1 << 30);
    for (int a = 0; a < 21; ++a) {
        for (int b = 0; b < 21; ++b) {
            t.subMin = std::min<int>(t.subMin, t.subAA[a][b]);
            t.subMax = std::max<int>(t.subMax, t.subAA[a][b]);
            t.m3Min = std::min<int>(t.m3Min, (int)t.m3di[a][b]);
            t.m3Max = std::max<int>(t.m3Max, (int)t.m3di[a][b]);
        }
    }
    const int ns = t.subMax - t.subMin + 1, nm = t.m3Max - t.m3Min + 1;
    t.s0.assign((size_t)ns * nm, 0.0f);
    for (int s = 0; s < ns; ++s) {
        for (int m = 0; m < nm; ++m) {
            // same expression and operand types as LoLAlign::computeForwardScoreMatrix / computeDiScore
            const short sub = (short)(s + t.subMin);
            const float m3 = (float)(m + t.m3Min);
            t.s0[(size_t)s * nm + m] = static_cast<float>((sub * 1.4) + (m3 * 2.1));
        }
    }
    t.seqDist.resize(maxLen + 1);
    for (int d = 0; d <= maxLen; ++d) t.seqDist[d] = std::log(1 + std::abs((float)d));
}

void LolStructures::add(const float* px, const float* py, const float* pz, const unsigned char* paa,
                        const unsigned char* pss, const char* pch, int L) {
    offset.push_back((long long)x.size());
    length.push_back(L);
    x.insert(x.end(), px, px + L);
    y.insert(y.end(), py, py + L);
    z.insert(z.end(), pz, pz + L);
    aa.insert(aa.end(), paa, paa + L);
    ss.insert(ss.end(), pss, pss + L);
    aaChar.insert(aaChar.end(), pch, pch + L);
    maxLen = std::max(maxLen, L);
}

namespace {
// Verbatim logic of mmseqs Matcher::compressAlignment.
std::string compressAlignment(const std::string& bt) {
    std::string ret;
    char state = 'M';
    size_t counter = 0;
    for (size_t i = 0; i < bt.size(); ++i) {
        if (bt[i] != state) {
            ret.append(std::to_string(counter));
            ret.push_back(state);
            state = bt[i];
            counter = 1;
        } else {
            counter++;
        }
    }
    ret.append(std::to_string(counter));
    ret.push_back(state);
    return ret;
}
}  // namespace

LolRecord finalizeRecord(const LolGpuRaw& raw, const char* querySeq, int queryLen, const char* targetSeq,
                         int targetLen, int multiDomain) {
    // tail of LoLAlign::align() (+ qqScore from LoLAlign::initQuery), same types and order
    std::vector<char> aq(queryLen + 1, 0), at(targetLen + 1, 0);
    for (int v : raw.aq) aq[v] = 1;
    for (int v : raw.at) at[v] = 1;
    float qqScore = raw.qqLolSum;
    qqScore = (qqScore + 3 * raw.qqDiSum);
    if (multiDomain == 0) qqScore = qqScore / std::pow(queryLen * queryLen, 0.25);

    const int A = raw.anchorLength;
    const float maxLolScore = raw.maxLolScore;
    const float maxAA3DiScore = raw.maxAA3Di;
    const float normalizedLolscoreSelfhit = raw.normSelf;
    float seqId = 0.0;
    std::string backtrace;
    int matches = 0, queryCount = 0, targetCount = 0;
    while (matches < A) {
        if (aq[queryCount] != 0 && at[targetCount] != 0) {
            backtrace.append(1, 'M');
            matches++;
            if (querySeq[queryCount] == targetSeq[targetCount]) seqId += 1.0;
            queryCount++;
            targetCount++;
        } else if (at[targetCount] == 0) {
            backtrace.append(1, 'D');
            targetCount++;
        } else if (aq[queryCount] == 0) {
            backtrace.append(1, 'I');
            queryCount++;
        }
    }
    LolRecord r;
    r.seqId = seqId / (float)A;
    r.qcov = A / (float)queryLen;
    r.dbcov = A / (float)targetLen;
    double eval;
    if (multiDomain == 0) {
        eval = (((maxLolScore + 3 * maxAA3DiScore) * normalizedLolscoreSelfhit / A) / qqScore) /
               std::pow(queryLen * targetLen, 0.25);
        r.score = (((maxLolScore + 3 * maxAA3DiScore) * normalizedLolscoreSelfhit / A)) /
                  std::pow(queryLen * targetLen, 0.25);
    } else {
        eval = (((maxLolScore + 3 * maxAA3DiScore) * normalizedLolscoreSelfhit / A) / qqScore);
        r.score = (((maxLolScore + 3 * maxAA3DiScore) * normalizedLolscoreSelfhit / A));
    }
    r.eval = (float)eval;
    r.qLen = queryLen;
    r.dbLen = targetLen;
    size_t firstM = targetLen;
    int qLeftSkip = 0, tLeftSkip = 0;
    for (size_t i = 0; i < backtrace.size(); i++) {
        if (backtrace[i] == 'M') { firstM = i; break; }
        if (backtrace[i] == 'I') qLeftSkip++;
        else if (backtrace[i] == 'D') tLeftSkip++;
    }
    r.qStart = qLeftSkip;
    r.dbStart = tLeftSkip;
    r.qEnd = r.qStart;
    r.dbEnd = r.dbStart;
    for (size_t i = firstM; i < backtrace.size(); i++) {
        switch (backtrace[i]) {
            case 'M': r.qEnd++; r.dbEnd++; break;
            case 'I': r.qEnd++; break;
            case 'D': r.dbEnd++; break;
            default: break;
        }
    }
    r.qEnd--;
    r.dbEnd--;
    r.backtrace = compressAlignment(firstM <= backtrace.size() ? backtrace.substr(firstM) : std::string());
    r.alnLength = (int)r.backtrace.size();  // sic: length of the compressed string, as upstream
    return r;
}

std::string formatTrace(const LolGpuRaw& raw) {
    const std::vector<uint32_t>& w = raw.trace;
    auto f = [&](size_t k) { float v; std::memcpy(&v, &w[k], 4); return v; };
    auto i = [&](size_t k) { return (int)w[k]; };
    std::string out;
    char buf[256];
    size_t k = 0;
    while (k + 2 <= w.size()) {
        const char type = (char)w[k];
        const size_t n = w[k + 1];
        const size_t p = k + 2;
        if (p + n > w.size()) break;
        switch (type) {
            case 'S': std::snprintf(buf, sizeof buf, "S %.9g %.9g\n", f(p), f(p + 1)); out += buf; break;
            case 'C': std::snprintf(buf, sizeof buf, "C %d %d %d %.9g %.9g\n", i(p), i(p + 1), i(p + 2), f(p + 3), f(p + 4)); out += buf; break;
            case 'O': out += "O"; for (size_t a = 0; a < n; ++a) out += " " + std::to_string(i(p + a)); out += "\n"; break;
            case 'R': std::snprintf(buf, sizeof buf, "R %d %d %d %d %d %d %d %.9g %.9g\n", i(p), i(p + 1), i(p + 2), i(p + 3), i(p + 4), i(p + 5), i(p + 6), f(p + 7), f(p + 8)); out += buf; break;
            case 'I': {
                std::snprintf(buf, sizeof buf, "I %d %d %d %.9g %d %d %d %d %d", i(p), i(p + 1), i(p + 2), f(p + 3), i(p + 4), i(p + 5), i(p + 6), i(p + 7), i(p + 8));
                out += buf;
                const int np = i(p + 8);
                for (int a = 0; a < np && p + 9 + 2 * a + 1 < p + n; ++a) {
                    out += " " + std::to_string(i(p + 9 + 2 * a)) + ":" + std::to_string(i(p + 10 + 2 * a));
                }
                out += "\n";
                break;
            }
            case 'F': std::snprintf(buf, sizeof buf, "F %d %d %.9g %d\n", i(p), i(p + 1), f(p + 2), i(p + 3)); out += buf; break;
            case 'B': std::snprintf(buf, sizeof buf, "B %d %.9g\n", i(p), f(p + 1)); out += buf; break;
            case 'X': out += "X trace truncated\n"; break;
            default: break;
        }
        k = p + n;
    }
    return out;
}

}  // namespace lolcuda
