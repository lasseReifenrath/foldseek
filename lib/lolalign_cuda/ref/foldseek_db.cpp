#include "foldseek_db.h"

#include "Coordinate16.h"

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace lolref {

namespace {

struct IndexEntry {
    unsigned int key;
    size_t offset;
    size_t length;
};

std::vector<IndexEntry> readIndex(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<IndexEntry> idx;
    IndexEntry e;
    while (in >> e.key >> e.offset >> e.length) idx.push_back(e);
    std::sort(idx.begin(), idx.end(), [](const IndexEntry& a, const IndexEntry& b) { return a.key < b.key; });
    return idx;
}

std::string readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

FoldseekDb::FoldseekDb(const std::string& path) {
    const auto idxAA = readIndex(path + ".index");
    const auto idxSS = readIndex(path + "_ss.index");
    const auto idxCA = readIndex(path + "_ca.index");
    if (idxAA.size() != idxSS.size() || idxAA.size() != idxCA.size())
        throw std::runtime_error("inconsistent database " + path);
    const std::string dataAA = readFile(path);
    const std::string dataSS = readFile(path + "_ss");
    const std::string dataCA = readFile(path + "_ca");
    std::map<unsigned int, std::string> names;
    {
        std::ifstream in(path + ".lookup");
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            unsigned int k; std::string n;
            if (ls >> k >> n) names[k] = n;
        }
    }
    entries_.resize(idxAA.size());
    Coordinate16 c16;
    for (size_t i = 0; i < idxAA.size(); ++i) {
        Structure& s = entries_[i];
        s.key = idxAA[i].key;
        s.name = names.count(s.key) ? names[s.key] : std::to_string(s.key);
        // DBReader::getSeqLen: entry length minus newline and null byte
        const size_t L = std::max<size_t>(idxAA[i].length, 2) - 2;
        s.aa.assign(dataAA.data() + idxAA[i].offset, L);
        s.ss.assign(dataSS.data() + idxSS[i].offset, L);
        // Coordinate16::read with DBReader::getEntryLen (full index length), as in tmalign.cpp
        const float* xyz = c16.read(dataCA.data() + idxCA[i].offset, L, idxCA[i].length);
        s.x.assign(xyz, xyz + L);
        s.y.assign(xyz + L, xyz + 2 * L);
        s.z.assign(xyz + 2 * L, xyz + 3 * L);
        maxLen_ = std::max(maxLen_, (int)L);
    }
}

std::vector<std::pair<int, int>> makePairs(const FoldseekDb& qdb, const FoldseekDb& tdb, const std::string& pairFile,
                                           long long maxPairs) {
    std::vector<std::pair<int, int>> pairs;
    if (pairFile.empty()) {
        for (size_t q = 0; q < qdb.size(); ++q)
            for (size_t t = 0; t < tdb.size(); ++t) pairs.emplace_back((int)q, (int)t);
    } else {
        std::map<std::string, int> qn, tn;
        for (size_t i = 0; i < qdb.size(); ++i) qn[qdb[i].name] = (int)i;
        for (size_t i = 0; i < tdb.size(); ++i) tn[tdb[i].name] = (int)i;
        std::ifstream in(pairFile);
        if (!in) throw std::runtime_error("cannot open " + pairFile);
        std::string a, b;
        while (in >> a >> b) {
            auto qi = qn.find(a), ti = tn.find(b);
            if (qi != qn.end() && ti != tn.end()) pairs.emplace_back(qi->second, ti->second);
        }
    }
    if (maxPairs >= 0 && pairs.size() > (size_t)maxPairs) pairs.resize((size_t)maxPairs);
    return pairs;
}

}  // namespace lolref
