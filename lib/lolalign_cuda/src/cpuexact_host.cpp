// Host computation of the FwBwAligner::resetParams constants for the parity mode
// (glibc expf like the CPU; compiled with -ffp-contract=off as the emulation requires).
#include "lolcuda/fwbw_cpuexact.h"

namespace lolcuda {

cpuexact::Consts cpuexactConsts(float go, float ge, float T) { return cpuexact::makeConsts(go, ge, T, true); }

}  // namespace lolcuda
