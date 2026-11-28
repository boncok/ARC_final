/* STUB host: MicroMutableOpResolver<N> voi dung ten ham Add* cua TFLM. */
#pragma once
#include <stddef.h>
#include "tensorflow/lite/micro/micro_op_resolver.h"

namespace tflite {
template <unsigned int tOpCount>
class MicroMutableOpResolver : public MicroOpResolver {
public:
    MicroMutableOpResolver() {}
    TfLiteStatus AddOp(int) override { return kTfLiteOk; }
    TfLiteStatus AddAdd() { return kTfLiteOk; }
    TfLiteStatus AddBatchMatMul() { return kTfLiteOk; }
    TfLiteStatus AddConcatenation() { return kTfLiteOk; }
    TfLiteStatus AddConv2D() { return kTfLiteOk; }
    TfLiteStatus AddDepthwiseConv2D() { return kTfLiteOk; }
    TfLiteStatus AddLogistic() { return kTfLiteOk; }
    TfLiteStatus AddMaxPool2D() { return kTfLiteOk; }
    TfLiteStatus AddMul() { return kTfLiteOk; }
    TfLiteStatus AddPad() { return kTfLiteOk; }
    TfLiteStatus AddQuantize() { return kTfLiteOk; }
    TfLiteStatus AddReduceMax() { return kTfLiteOk; }
    TfLiteStatus AddReshape() { return kTfLiteOk; }
    TfLiteStatus AddResizeNearestNeighbor() { return kTfLiteOk; }
    TfLiteStatus AddSoftmax() { return kTfLiteOk; }
    TfLiteStatus AddStridedSlice() { return kTfLiteOk; }
    TfLiteStatus AddSub() { return kTfLiteOk; }
    TfLiteStatus AddSum() { return kTfLiteOk; }
    TfLiteStatus AddTranspose() { return kTfLiteOk; }
};
}  // namespace tflite
