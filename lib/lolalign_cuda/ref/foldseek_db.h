// Minimal reader for Foldseek structure databases (createdb output): <db> (amino acids),
// <db>_ss (3Di), <db>_ca (C-alpha coordinates, Coordinate16 or float), <db>.lookup (names).
// Uncompressed databases only (createdb default).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lolref {

struct Structure {
    unsigned int key = 0;
    std::string name;
    std::string aa;     // amino-acid letters (length L)
    std::string ss;     // 3Di letters (length L)
    std::vector<float> x, y, z;
    int length() const { return (int)aa.size(); }
};

class FoldseekDb {
public:
    explicit FoldseekDb(const std::string& path);
    size_t size() const { return entries_.size(); }
    const Structure& operator[](size_t i) const { return entries_[i]; }
    int maxSeqLen() const { return maxLen_; }

private:
    std::vector<Structure> entries_;
    int maxLen_ = 0;
};

// Pairs to align as (query index, target index): all-vs-all (limited to maxPairs if >= 0), or read
// from a file with one "queryName<TAB>targetName" per line (unknown names are skipped).
std::vector<std::pair<int, int>> makePairs(const FoldseekDb& qdb, const FoldseekDb& tdb, const std::string& pairFile,
                                           long long maxPairs);

}  // namespace lolref
