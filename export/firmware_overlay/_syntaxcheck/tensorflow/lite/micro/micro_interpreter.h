/* STUB host: chi khai bao API ma infer.cc dung (giong esp-tflite-micro). */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "tensorflow/lite/micro/micro_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace tflite {
class MicroInterpreter {
public:
    MicroInterpreter(const Model *model, const MicroOpResolver &resolver,
                     uint8_t *tensor_arena, size_t tensor_arena_size);
    TfLiteStatus AllocateTensors();
    TfLiteStatus Invoke();
    TfLiteTensor *input(size_t index);
    TfLiteTensor *output(size_t index);
    size_t outputs_size() const;
    size_t arena_used_bytes() const;
};
}  // namespace tflite
