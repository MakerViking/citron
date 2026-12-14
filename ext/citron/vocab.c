#include "bindings.h"
#undef DEPRECATED
#include "llama.h"

static VALUE vocab_class;
static void free_model(void *ptr) {
    struct llama_model **model = ptr;
    if (*model) llama_model_free(*model);
    xfree(ptr);
}
static const rb_data_type_t model_type = {
    "Citron::Vocab::Model", {NULL, free_model}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static struct llama_model **handle(VALUE value) {
    struct llama_model **ptr;
    TypedData_Get_Struct(value, struct llama_model *, &model_type, ptr);
    return ptr;
}

static const struct llama_vocab *vocabulary(VALUE value) {
    struct llama_model *model = *handle(value);
    if (!model) rb_raise(rb_eIOError, "vocabulary is closed");
    return llama_model_get_vocab(model);
}

static VALUE vocab_open(VALUE self, VALUE path) {
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    struct llama_model **model;
    VALUE result = TypedData_Make_Struct(vocab_class, struct llama_model *, &model_type, model);
    *model = llama_model_load_from_file(StringValueCStr(path), params);
    if (!*model) rb_raise(rb_eIOError, "could not open vocabulary");
    return result;
}

static VALUE vocab_close(VALUE self, VALUE value) {
    struct llama_model **model = handle(value);
    if (*model) llama_model_free(*model);
    *model = NULL;
    return Qnil;
}

static VALUE tokens(VALUE self, VALUE model, VALUE text) {
    const struct llama_vocab *v = vocabulary(model);
    StringValue(text);
    long length = RSTRING_LEN(text);
    if (length > INT32_MAX) rb_raise(rb_eRangeError, "prompt too long");
    int n = -llama_tokenize(v, RSTRING_PTR(text), length, NULL, 0, true, true);
    if (n <= 0) rb_raise(rb_eArgError, "empty prompt");
    VALUE storage;
    llama_token *ids = RB_ALLOCV_N(llama_token, storage, n);
    if (llama_tokenize(v, RSTRING_PTR(text), length, ids, n, true, true) != n)
        rb_raise(rb_eRuntimeError, "tokenization failed");
    VALUE result = rb_ary_new_capa(n);
    for (int i = 0; i < n; ++i) rb_ary_push(result, INT2NUM(ids[i]));
    RB_ALLOCV_END(storage);
    return result;
}

static VALUE piece(VALUE self, VALUE model, VALUE token) {
    const struct llama_vocab *v = vocabulary(model);
    int id = NUM2INT(token);
    char local[256];
    int n = llama_token_to_piece(v, id, local, sizeof(local), 0, false);
    if (n >= 0) return rb_str_new(local, n);
    VALUE result = rb_str_new(NULL, -n);
    if (llama_token_to_piece(v, id, RSTRING_PTR(result), -n, 0, false) != -n)
        rb_raise(rb_eRuntimeError, "invalid token piece");
    return result;
}

// Every generated token passes through here first. An ID outside the
// vocabulary (0xFFFFFFFF is the GPU argmax/top-k "no winner" sentinel) means
// the logits were non-finite, so stop with a clear error instead of a
// RangeError or emitting garbage.
static VALUE eog(VALUE self, VALUE model, VALUE token) {
    const struct llama_vocab *v = vocabulary(model);
    long long id = NUM2LL(token);
    if (id < 0 || id >= llama_vocab_n_tokens(v))
        rb_raise(rb_eRuntimeError, "GPU produced invalid token %lld (non-finite logits); generation aborted", id);
    return llama_vocab_is_eog(v, (llama_token)id) ? Qtrue : Qfalse;
}

void citron_init_vocab(VALUE citron) {
    VALUE mod = rb_define_module_under(citron, "Vocab");
    vocab_class = rb_define_class_under(mod, "Model", rb_cObject);
    rb_undef_alloc_func(vocab_class);
    rb_define_singleton_method(mod, "open", vocab_open, 1);
    rb_define_singleton_method(mod, "close", vocab_close, 1);
    rb_define_singleton_method(mod, "tokens", tokens, 2);
    rb_define_singleton_method(mod, "piece", piece, 2);
    rb_define_singleton_method(mod, "eog?", eog, 2);
}
