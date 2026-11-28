/* STUB cho gcc -fsyntax-only tren host (khong phai ESP-IDF that). */
#pragma once
#include <stddef.h>
#include <stdlib.h>
#define MALLOC_CAP_SPIRAM (1 << 10)
#define MALLOC_CAP_8BIT   (1 << 2)
void *heap_caps_aligned_alloc(size_t alignment, size_t size, int caps);
void *heap_caps_malloc(size_t size, int caps);
