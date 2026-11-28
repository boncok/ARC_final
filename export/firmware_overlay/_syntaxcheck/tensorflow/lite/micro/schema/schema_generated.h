/* STUB host cho schema TFLite (du de bien dich infer.cc). */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define TFLITE_SCHEMA_VERSION (3)

typedef enum { kTfLiteOk = 0, kTfLiteError = 1 } TfLiteStatus;
typedef enum { kTfLiteNoType = 0, kTfLiteFloat32 = 1, kTfLiteInt32 = 2, kTfLiteUInt8 = 3,
               kTfLiteInt64 = 4, kTfLiteString = 5, kTfLiteBool = 6, kTfLiteInt16 = 7,
               kTfLiteInt8 = 9 } TfLiteType;

typedef struct { int size; int *data; } TfLiteIntArray;
typedef struct { float scale; int32_t zero_point; } TfLiteQuantizationParams;
typedef struct {
    TfLiteType type;
    TfLiteIntArray *dims;
    size_t bytes;
    TfLiteQuantizationParams params;
    union { int8_t *int8; int16_t *int16; int32_t *i32; int64_t *i64; float *f; uint8_t *uint8; } data;
} TfLiteTensor;

namespace tflite {
class Model {
public:
    unsigned int version() const;
};
const Model *GetModel(const void *buffer);
}  // namespace tflite
