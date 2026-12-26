/* a GPU call's result in the error shape (osmos/err_hip.h) */
#include "osmos/err_hip.h"

#ifdef _WIN32
/* COFF has no weak definitions (lld sees a duplicate against test-local
   overrides); /alternatename resolves osmos_hip_fault to this default only
   when the binary does not define its own. */
bool hip_err_fault_default(const char *what)
{
  (void)what;
  return false;
}
#pragma comment(linker, "/alternatename:osmos_hip_fault=hip_err_fault_default")
#else
__attribute__((weak)) bool osmos_hip_fault(const char *what)
{
  (void)what;
  return false;
}
#endif

bool osmos_hip(hipError_t e, char err[OSMOS_ERR], const char *what)
{
  if (e == hipSuccess && !osmos_hip_fault(what))
    return true;
  return osmos_fail(err, "%s: %s", what, e == hipSuccess ? "failed (the fault seam's)" : hipGetErrorString(e));
}
