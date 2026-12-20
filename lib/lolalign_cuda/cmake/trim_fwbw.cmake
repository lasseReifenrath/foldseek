# Copies IN to OUT, dropping everything from the `int fwbw(int argc` module function on.
file(READ ${IN} content)
string(FIND "${content}" "int fwbw(int argc" pos)
if(pos EQUAL -1)
    message(FATAL_ERROR "trim_fwbw: marker 'int fwbw(int argc' not found in ${IN}")
endif()
string(SUBSTRING "${content}" 0 ${pos} content)
file(WRITE ${OUT} "// Generated from ${IN} (module entry point removed)\n${content}")
