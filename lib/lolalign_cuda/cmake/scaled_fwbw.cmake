# Copies the trimmed Fwbw.cpp (IN) to OUT with FwBwAligner::runFwBw<false, 0> (LoL-align's call)
# running the scaled-mantissa forward-backward (ref/fwbw_scaled.h); flagged calls fall back to the
# original forward / backward / computeProbabilityMatrix.
file(READ ${IN} src)
set(old "template<>
void FwBwAligner::runFwBw<false, 0>() {
    forward<false>();
    backward<false>();
    computeProbabilityMatrix<false>();
}")
string(FIND "${src}" "${old}" pos)
if(pos EQUAL -1)
    message(FATAL_ERROR "scaled_fwbw: runFwBw<false, 0> body not found in ${IN}")
endif()
set(new "#include \"fwbw_scaled.h\"
template<>
void FwBwAligner::runFwBw<false, 0>() {
    static thread_local lolscaled::Workspace ws;
    P = zm;
    if (lolscaled::fwbw(scoreForward, (int)rowSeqLen, (int)colSeqLen, exp_go, exp_ge, zm, maxP, ws) == 0) return;
    forward<false>();
    backward<false>();
    computeProbabilityMatrix<false>();
}")
string(REPLACE "${old}" "${new}" src "${src}")
file(WRITE ${OUT} "// Generated from ${IN} with the scaled forward-backward (cmake/scaled_fwbw.cmake)\n${src}")
