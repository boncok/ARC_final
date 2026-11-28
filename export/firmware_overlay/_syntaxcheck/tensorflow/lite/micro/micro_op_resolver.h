/* STUB host: lop co so MicroOpResolver (giong esp-tflite-micro). */
#pragma once
#include <stdint.h>
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace tflite {
class MicroOpResolver {
public:
    virtual ~MicroOpResolver() {}
    virtual TfLiteStatus AddOp(int op_code) = 0;
};
}  // namespace tflite
