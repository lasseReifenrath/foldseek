# Copies Foldseek's LoLAlign.cpp (IN) to OUT with trace hooks (ref/lol_dump.h) inserted.
# Every anchor must occur exactly once; otherwise the upstream file changed and the hooks
# need review.
file(READ ${IN} src)

function(insert_unique anchor text where)
    string(FIND "${src}" "${anchor}" first)
    string(FIND "${src}" "${anchor}" last REVERSE)
    if(first EQUAL -1)
        message(FATAL_ERROR "instrument_lolalign: anchor not found:\n${anchor}")
    endif()
    if(NOT first EQUAL last)
        message(FATAL_ERROR "instrument_lolalign: anchor not unique:\n${anchor}")
    endif()
    if(where STREQUAL "after")
        string(REPLACE "${anchor}" "${anchor}${text}" src "${src}")
    else()
        string(REPLACE "${anchor}" "${text}${anchor}" src "${src}")
    endif()
    set(src "${src}" PARENT_SCOPE)
endfunction()

insert_unique("#include \"LoLAlign.h\"\n" "#include \"lol_dump.h\"\n" after)
insert_unique("    minLolMatrixIndex = queryLen;\n"
    "    LOLDUMP(\"P %u %d %d %d\\n\", dbKey, queryLen, targetLen, startAnchorLength);\n" after)
insert_unique("    fwbwaln->runFwBw<false, 0>();\n"
    "    LOLDUMP(\"S %.9g %.9g\\n\", fwbwaln->maxP, fwbwaln->temperature);\n" after)
insert_unique("        startAnchorScores[startAnchor] = maxSubArray(lolScoreVec, diagLength);\n"
    "        LOLDUMP(\"C %d %d %d %.9g %.9g\\n\", startAnchor, maxIndexX, maxIndexY, maxScore, startAnchorScores[startAnchor]);\n" after)
insert_unique("    indexSort(startAnchorScores, startAnchorIndex, numStartAnchors);\n"
    "    if (loldump::out) { std::fprintf(loldump::out, \"O\"); for (int k = 0; k < numStartAnchors; ++k) std::fprintf(loldump::out, \" %d\", startAnchorIndex[k]); std::fprintf(loldump::out, \"\\n\"); }\n" after)
insert_unique("                    float** fwbwP = fwbwaln->getProbabiltyMatrix();\n"
    "                    LOLDUMP(\"R %d %d %d %d %d %d %d %.9g %.9g\\n\", startAnchorIter, startAnchor, iteration, gaps[0], gaps[1], gaps[2], gaps[3], fwbwaln->temperature, fwbwaln->maxP);\n" before)
insert_unique("            if (newAnchorLength[startAnchor] == 0) {\n"
    "            loldump::iter(startAnchorIter, startAnchor, iteration, maxP, newAnchorLength[startAnchor], anchorLength[startAnchor], maxLolMatrixIndex, addSeq, anchorQuery[startAnchor], queryLen, anchorTarget[startAnchor], targetLen);\n" before)
insert_unique("        if (totalLolScore > maxLolScore){\n"
    "        LOLDUMP(\"F %d %d %.9g %d\\n\", startAnchorIter, startAnchor, totalLolScore, anchorLength[startAnchor]);\n" before)
insert_unique("    float seqId = 0.0;\n"
    "    LOLDUMP(\"B %d %.9g\\n\", maxLolIdx, maxLolScore);\n" before)

file(WRITE ${OUT} "// Generated from ${IN} with trace hooks (cmake/instrument_lolalign.cmake)\n${src}")
