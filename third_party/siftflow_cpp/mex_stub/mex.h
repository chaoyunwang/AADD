#ifndef AADD_MEX_STUB_H
#define AADD_MEX_STUB_H

#include <cstddef>
#include <cstdio>
#include <cstdlib>

struct mxArray {};
typedef std::size_t mwSize;

enum mxComplexity { mxREAL = 0, mxCOMPLEX = 1 };
enum mxClassID {
    mxUNKNOWN_CLASS = 0,
    mxDOUBLE_CLASS,
    mxSINGLE_CLASS,
    mxINT8_CLASS,
    mxUINT8_CLASS,
    mxINT16_CLASS,
    mxUINT16_CLASS,
    mxINT32_CLASS,
    mxUINT32_CLASS
};

inline int mxGetNumberOfDimensions(const mxArray*) { return 0; }
inline const mwSize* mxGetDimensions(const mxArray*) { return nullptr; }
inline void* mxGetData(const mxArray*) { return nullptr; }
inline bool mxIsClass(const mxArray*, const char*) { return false; }
inline mxArray* mxCreateNumericArray(int, const mwSize*, mxClassID, mxComplexity) { return nullptr; }
inline void mexErrMsgTxt(const char* msg) {
    std::fprintf(stderr, "SIFTflow error: %s\n", msg);
    std::abort();
}
inline int mexPrintf(const char* fmt, ...) {
    (void)fmt;
    return 0;
}

#endif
