// WIN debug: the four WIN-5.2 crash tests die in _invoke_watson (c0000409) with no stack. This handler prints
// the symbolized backtrace on the CRT's invalid-parameter fastfail, then lets it crash as before. The next
// green pass can delete this (with the -g in GPU_TEST_CFLAGS).
#pragma once
#ifdef _WIN32
#include <crtdbg.h>
#include <windows.h>
/* port.h #undefs windows.h's SAL IN/OUT/OPTIONAL (lfm3's `IN = KV * 64`); dbghelp's prototypes need them back */
#pragma push_macro("IN")
#pragma push_macro("OUT")
#pragma push_macro("OPTIONAL")
#define IN
#define OUT
#define OPTIONAL
#include <dbghelp.h>
#pragma pop_macro("OPTIONAL")
#pragma pop_macro("OUT")
#pragma pop_macro("IN")
#include <intrin.h>
#include <stdio.h>
#pragma comment(lib, "dbghelp.lib")

static void win_crash_dump(unsigned nframes) {
  void* stack[24];
  unsigned n = CaptureStackBackTrace(1, nframes < 24 ? nframes : 24, stack, NULL);
  HANDLE proc = GetCurrentProcess();
  for (unsigned i = 0; i < n; i++) {
    SYMBOL_INFO* sym = (SYMBOL_INFO*) calloc(1, sizeof(SYMBOL_INFO) + 256);
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen = 255;
    DWORD64 disp = 0;
    if (SymFromAddr(proc, (DWORD64) stack[i], &disp, sym))
      fprintf(stderr, "  #%u %s+0x%lx  [%p]\n", i, sym->Name, (unsigned long) disp, stack[i]);
    else
      fprintf(stderr, "  #%u [%p]\n", i, stack[i]);
    free(sym);
  }
  fflush(stderr);
}

static void __cdecl win_crash_on_bad_param(const wchar_t*, const wchar_t*, const wchar_t*, unsigned, uintptr_t) {
  fputs("invalid parameter handler:\n", stderr);
  win_crash_dump(20);
}

// call first in main()
static void win_crash_trace(void) {
  SymInitialize(GetCurrentProcess(), NULL, TRUE);
  _set_invalid_parameter_handler(win_crash_on_bad_param);
}
#else
static void win_crash_trace(void) {}
#endif
