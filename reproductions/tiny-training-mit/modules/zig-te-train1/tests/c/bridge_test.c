#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "genNN.h"

extern int te_init(void);
extern int te_is_ready(void);
extern int te_input_width(void);
extern int te_input_height(void);
extern int te_input_channels(void);
extern int te_num_classes(void);
extern int te_input_size(void);
extern signed char *te_input_ptr(void);
extern void te_run_inference(void);
extern void te_get_logits(signed char *out);
extern void te_get_scores(int32_t *out);
extern void te_get_binary_scores(int32_t *out);
extern void te_train_binary_step(int label);
extern void te_get_binary_debug(int32_t *out);
extern void te_get_input_sig(signed char *out, int n);
extern void te_get_memory(int32_t *out);
extern void te_get_static_memory(int32_t *out);
extern void te_reset_weights(void);
extern void te_set_binary_lr(float value);
extern float te_get_binary_lr(void);
extern const char *te_backend_name(void);

static signed char input[12];
static signed char output[10] = {-128, -1, 0, 1, 127};
static int32_t features[2];
static int snapshots, resets, inferences;

signed char *getInput(void) { return input; }
signed char *getOutput(void) { return output; }
void invoke_inf(void) { inferences++; }
void te_snapshot_weights(void) { snapshots++; }
void te_reset_weights_to_initial(void) { resets++; }
void te_get_pooled_features(int32_t *out) { memcpy(out, features, sizeof(features)); }

static void train(int label, int x, int y) {
    features[0] = x;
    features[1] = y;
    te_train_binary_step(label);
}

static void test_initialization(void) {
    assert(te_is_ready() == 0);
    assert(te_init() == 0);
    assert(te_init() == 0);
    assert(te_is_ready() == 1 && snapshots == 1);
    assert(te_input_width() == 2 && te_input_height() == 2 && te_input_channels() == 3);
    assert(te_input_size() == 12 && te_num_classes() == 10);
    assert(te_input_ptr() == input);
    assert(strcmp(te_backend_name(), "test-model") == 0);
}

static void test_centroid_training(void) {
    int32_t scores[10], first[10], debug[5];
    te_get_binary_scores(scores);
    for (int i = 0; i < 10; i++) assert(scores[i] == 0);
    train(0, 128, 0);
    te_get_binary_scores(scores);
    assert(scores[0] == 0 && scores[1] == 0);
    train(1, 0, 128);
    te_get_binary_scores(scores);
    assert(scores[1] == 262144 && scores[0] == -262144);
    for (int i = 2; i < 10; i++) assert(scores[i] == 0);
    te_get_binary_debug(debug);
    assert(debug[0] == 2 && debug[1] == 2000000 && debug[3] == 2);

    train(0, 64, 0);
    train(1, 0, 64);
    te_get_binary_scores(first);
    te_reset_weights();
    assert(resets == 1);
    train(1, 0, 64);
    train(0, 64, 0);
    train(0, 128, 0);
    train(1, 0, 128);
    features[1] = 64;
    te_get_binary_scores(scores);
    assert(memcmp(first, scores, sizeof(scores)) == 0);
    train(-1, 0, 0);
    train(2, 0, 0);
    te_get_binary_debug(debug);
    assert(debug[3] == 4);
    te_reset_weights();
    te_get_binary_debug(debug);
    assert(debug[0] == 0 && debug[1] == 0 && debug[3] == 0);
    te_get_binary_scores(scores);
    assert(scores[0] == 0 && scores[1] == 0);
}

static void test_readouts_and_bounds(void) {
    signed char raw[14];
    int32_t scores[10], memory[8], debug[5];
    const int before = inferences;
    te_run_inference();
    assert(inferences == before + 1);
    te_get_logits(raw);
    assert(memcmp(raw, output, sizeof(output)) == 0);
    te_get_scores(scores);
    for (int i = 0; i < 10; i++) assert(scores[i] == output[i] * 1024);
    for (int i = 0; i < 12; i++) input[i] = (signed char)(i - 6);
    memset(raw, 99, sizeof(raw));
    te_get_input_sig(raw, 14);
    assert(memcmp(raw, input, sizeof(input)) == 0 && raw[12] == 99);
    te_get_input_sig(raw, 0);
    te_get_input_sig(raw, -1);
    assert(raw[0] == -6);
    te_get_memory(memory);
    assert(memory[0] == 100 && memory[1] == 200 && memory[2] == 2056);
    assert(memory[3] == 2156 && memory[4] == 12);
    assert(memory[5] == 300 && memory[6] == 200 && memory[7] == 100);
    te_set_binary_lr(0.25f);
    te_set_binary_lr(0.0f);
    te_set_binary_lr(10.0f);
    te_set_binary_lr(-1.0f);
    te_set_binary_lr(NAN);
    assert(te_get_binary_lr() == 0.25f);
    te_get_binary_debug(debug);
    assert(debug[4] == 250000);
    te_get_logits(NULL);
    te_get_scores(NULL);
    te_get_binary_scores(NULL);
    te_get_binary_debug(NULL);
    te_get_input_sig(NULL, 12);
    te_get_memory(NULL);
    te_get_static_memory(NULL);
}

int main(void) {
    test_initialization();
    test_centroid_training();
    test_readouts_and_bounds();
    puts("C bridge: initialization, prototype training, reset, readouts and bounds passed");
    return 0;
}
