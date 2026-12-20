#pragma once
#include <ruby.h>
#include <stdint.h>

/* A view retains its owner. Closing a mapping invalidates all derived views. */
VALUE citron_buffer(void *address, size_t size, VALUE owner, int mapped_file);
VALUE citron_buffer_slice(VALUE buffer, size_t offset, size_t length);
void citron_buffer_close(VALUE buffer);
const void *citron_buffer_input(VALUE value, size_t bytes);
void *citron_buffer_output(VALUE value, size_t bytes);
void citron_transfer_file(int fd, int64_t pos, char *p, size_t left, int restore, int *busy);
void citron_init_compute(VALUE citron);
void citron_init_weights(VALUE citron);
void citron_init_vocab(VALUE citron);
void citron_init_vision(VALUE citron);
const struct llama_model *citron_vocab_model(VALUE vocab);
