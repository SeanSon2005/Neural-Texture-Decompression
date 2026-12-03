// Scalar neural texture decoder: one thread per request, lanes may hold different
// materials. The decoder itself is in ntc_common/ntc_decode.h.

#include <vx_spawn2.h>
#include "ntc_decode.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < arg->num_items)
    ntc_decode_scalar(arg, i);
}
