// Reads LoLAlign's private, hard-coded 3Di score table so the GPU port uses exactly the same
// values (no hand-copied numbers). Uses the explicit-instantiation access rule: access checks do
// not apply to template arguments of explicit instantiations.
#include "LoLAlign.h"

#include "lol_tables.h"

namespace {
struct Table3DiTag {
    typedef const float (LoLAlign::*type)[20][20];
    friend type get(Table3DiTag);
};
template <typename Tag, typename Tag::type M>
struct Rob {
    friend typename Tag::type get(Tag) { return M; }
};
template struct Rob<Table3DiTag, &LoLAlign::scoringMatrix3Di>;
}  // namespace

namespace lolref {

void get3DiTable(float out[20][20]) {
    LoLAlign tmp(4, false, 1, 1);
    const float (&t)[20][20] = tmp.*get(Table3DiTag());
    for (int a = 0; a < 20; ++a)
        for (int b = 0; b < 20; ++b) out[a][b] = t[a][b];
}

}  // namespace lolref
