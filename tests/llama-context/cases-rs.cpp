// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // a second partial removal while one is pending must be refused
            ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1);
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens
        constexpr float nmse_eps = 0.0;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // the replay ran in single-token ubatches, which hold no snapshot that deep
        CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1) &&
                    !llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1),
                "a rollback past the snapshots of single-token ubatches was accepted");

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// after a ubatch of n tokens, probe rollbacks from deepest to shallowest: every rollback past the
// snapshots that ubatch guarantees is refused and the deepest guaranteed one is accepted
struct case_rollback_bound : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_bound"; }

    const char * description() const override {
        return "seq_rm accepts exactly the rollbacks whose snapshots the last ubatch wrote";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);

        // the DSV4 cache rebuilds snapshot d from the state before the ubatch, so d <= n is exact;
        // the recurrent memory gets snapshots 0..n-1 from ggml_ssm_scan, only for n <= n_rs_seq + 1
        const bool from_ubatch_start = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        for (const uint32_t n : { 1u, 2u, n_rs_seq + 1, n_rs_seq + 2 }) {
            const uint32_t r_max = from_ubatch_start ? std::min(n, n_rs_seq) : (n <= n_rs_seq + 1 ? n - 1 : 0);

            ctx = make_ctx();
            if (!ctx) {
                return case_result::fail();
            }

            const llama_pos pos_end = n_prefix + (llama_pos) n;

            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) &&
                        decode_gen(ctx.get(), n_vocab, 0, n_prefix, pos_end),
                    "the prefix / ubatch decode failed");

            for (uint32_t r = n_rs_seq + 1; r > r_max; --r) {
                CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r, -1),
                        "rollback " + std::to_string(r) + " after a " + std::to_string(n) + "-token ubatch was accepted");
            }

            if (r_max > 0) {
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r_max, -1),
                        "rollback " + std::to_string(r_max) + " after a " + std::to_string(n) + "-token ubatch was refused");
            }
        }

        TLOG_INF("%s: rollback bounds hold for ubatches of 1, 2, %u and %u tokens\n", __func__, n_rs_seq + 1, n_rs_seq + 2);

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with a second sequence, then keep decoding both
struct case_shared_seq_reserve : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared"; }

    const char * description() const override {
        return "sequences sharing cells keep decoding correctly after a seq_cp";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_seqs     = 2;
        constexpr uint32_t n_prompt   = 128;
        constexpr uint32_t n_continue = 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
            TLOG_ERR("%s: prompt decode failed\n", __func__);
            return case_result::fail();
        }

        // this is what llama-batched-bench does for -pps
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after seq_cp)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }
};

// numbered device stores (llama_state_seq_get_data_store), which hold llama-server's context checkpoints on the devices
// (--ctx-checkpoints-vram), against the host path that holds them otherwise:
// - a state saved into a store and restored from it continues with the same logits, bit for bit, as the state saved and
//   restored over the host; both follow the live continuation
// - the store's host copy is the host blob, byte for byte, also when it is made on another thread while the context
//   decodes (the server's background move to the host)
// - two stores of one sequence keep their own states; a freed store, or a blob of another fill, restores nothing
// the partial variant is the server's (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY: the recurrent state only, the positions
// after the checkpoint removed from the rest)
struct case_state_store : ctx_test {
    explicit case_state_store(bool partial_) : partial(partial_) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return partial ? "store_p" : "store"; }

    const char * description() const override {
        return partial ? "partial states in numbered device stores restore as from the host, copy to the host, stay apart"
                       : "whole states in numbered device stores restore as from the host, copy to the host, stay apart";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prompt = 24;
        constexpr llama_pos n_cont   = 6;

        const llama_state_seq_flags flags = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;

        ctx_opts opts;
        opts.n_ctx     = 256;
        opts.n_seq_max = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_context * lctx = ctx.get();

        using run_logits = std::vector<std::vector<float>>;

        // decode [p0, p1) of seq 0 one token at a time, with the logits after each
        const auto run_seq = [&](llama_pos p0, llama_pos p1, run_logits & out) {
            out.clear();
            for (llama_pos pos = p0; pos < p1; ++pos) {
                std::vector<float> logits;
                if (!decode_one(lctx, gen_token(n_vocab, 0, pos), pos, 0) || !get_current_logits(lctx, logits)) {
                    return false;
                }
                out.push_back(std::move(logits));
            }
            return true;
        };

        const auto bitwise_equal = [](const run_logits & a, const run_logits & b) {
            if (a.size() != b.size()) {
                return false;
            }
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size()*sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };

        const auto nmse = [](const run_logits & a, const run_logits & b) {
            logits_diff diff;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                diff.add(a[i].data(), b[i].data(), std::min(a[i].size(), b[i].size()));
            }
            return diff.nmse();
        };

        // as the server restores a checkpoint at p: its state, then the positions from p on removed
        const auto trim = [&](llama_pos p) {
            return llama_memory_seq_rm(llama_get_memory(lctx), 0, p, -1);
        };

        const auto store_save = [&](int32_t store, std::vector<uint8_t> & meta) {
            meta.resize(llama_state_seq_get_size_ext(lctx, 0, flags | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            return llama_state_seq_get_data_store(lctx, meta.data(), meta.size(), 0, store, flags) == meta.size();
        };

        const auto store_load = [&](int32_t store, const std::vector<uint8_t> & meta) {
            return llama_state_seq_set_data_store(lctx, meta.data(), meta.size(), 0, store, flags) == meta.size();
        };

        const auto store_copy = [&](int32_t store, const std::vector<uint8_t> & meta, std::vector<uint8_t> & out) {
            out.resize(llama_state_seq_store_get_size_host(lctx, 0, store));
            return !out.empty() &&
                llama_state_seq_store_get_data_host(lctx, meta.data(), meta.size(), out.data(), out.size(), 0, store) == out.size();
        };

        CTX_REQUIRE(decode_gen(lctx, n_vocab, 0, 0, n_prompt), "prompt decode failed");

        // the state at the prompt's end, on the host and in store 0
        std::vector<uint8_t> host0;
        std::vector<uint8_t> meta0;
        CTX_REQUIRE(get_seq_state(lctx, 0, flags, host0), "host save failed");
        CTX_REQUIRE(store_save(0, meta0), "store 0 save failed");
        TLOG_INF("%s: host state %zu bytes, store blob %zu bytes, store %zu bytes\n", __func__,
                host0.size(), meta0.size(), llama_state_seq_store_get_size_host(lctx, 0, 0) - meta0.size());

        std::vector<uint8_t> copy0;
        CTX_REQUIRE(store_copy(0, meta0, copy0), "host copy of store 0 failed");
        CTX_REQUIRE(blobs_equal(host0, copy0), "the host copy of store 0 differs from the host state");

        run_logits ref0;
        run_logits from_host;
        run_logits from_store;
        CTX_REQUIRE(run_seq(n_prompt, n_prompt + n_cont, ref0), "reference decode failed");

        CTX_REQUIRE(set_seq_state(lctx, 0, flags, host0) && trim(n_prompt), "host restore failed");
        CTX_REQUIRE(run_seq(n_prompt, n_prompt + n_cont, from_host), "decode after the host restore failed");

        CTX_REQUIRE(store_load(0, meta0) && trim(n_prompt), "store 0 restore failed");
        CTX_REQUIRE(run_seq(n_prompt, n_prompt + n_cont, from_store), "decode after the store restore failed");

        CTX_REQUIRE(bitwise_equal(from_host, from_store), "the store restore continues with other logits than the host restore");
        TLOG_INF("%s: restore vs the live state, nmse = %.3e\n", __func__, nmse(ref0, from_store));
        CTX_REQUIRE(nmse(ref0, from_store) <= NMSE_THRESHOLD, "the restored state does not follow the live one");

        // the state after the continuation into store 1, while store 0 keeps the prompt's end
        std::vector<uint8_t> host1;
        std::vector<uint8_t> meta1;
        CTX_REQUIRE(get_seq_state(lctx, 0, flags, host1), "host save 1 failed");
        CTX_REQUIRE(store_save(1, meta1), "store 1 save failed");

        run_logits ref1;
        CTX_REQUIRE(run_seq(n_prompt + n_cont, n_prompt + 2*n_cont, ref1), "reference decode 1 failed");

        // store 1's host copy on another thread, while the context restores store 0 and decodes from it
        std::vector<uint8_t> copy1(llama_state_seq_store_get_size_host(lctx, 0, 1));
        size_t n_copy1 = 0;
        std::thread th([&]() {
            n_copy1 = llama_state_seq_store_get_data_host(lctx, meta1.data(), meta1.size(), copy1.data(), copy1.size(), 0, 1);
        });

        run_logits again0;
        const bool ok0 = store_load(0, meta0) && trim(n_prompt) && run_seq(n_prompt, n_prompt + n_cont, again0);
        th.join();

        CTX_REQUIRE(ok0, "store 0 restore after store 1 was filled failed");
        CTX_REQUIRE(bitwise_equal(again0, from_store), "store 0 changed when store 1 was filled");
        CTX_REQUIRE(n_copy1 > 0 && n_copy1 == copy1.size(), "host copy of store 1 on another thread failed");
        CTX_REQUIRE(blobs_equal(host1, copy1), "the host copy of store 1 differs from the host state");

        run_logits from1;
        CTX_REQUIRE(store_load(1, meta1) && trim(n_prompt + n_cont), "store 1 restore failed");
        CTX_REQUIRE(run_seq(n_prompt + n_cont, n_prompt + 2*n_cont, from1), "decode after the store 1 restore failed");
        CTX_REQUIRE(nmse(ref1, from1) <= NMSE_THRESHOLD, "store 1 does not follow the live state");

        // the host copy restores like the host state (the server's checkpoint after its move to the host)
        run_logits from_copy;
        CTX_REQUIRE(set_seq_state(lctx, 0, flags, copy0) && trim(n_prompt), "restore of the host copy failed");
        CTX_REQUIRE(run_seq(n_prompt, n_prompt + n_cont, from_copy), "decode after the host copy restore failed");
        CTX_REQUIRE(bitwise_equal(from_copy, from_host), "the host copy continues with other logits than the host state");

        // a blob of another fill, or a freed store, restores nothing
        CTX_REQUIRE(!store_load(1, meta0), "store 1 accepted the blob of store 0");
        llama_state_seq_store_free(lctx, 0, 0);
        CTX_REQUIRE(llama_state_seq_store_get_size_host(lctx, 0, 0) == 0, "a freed store still has a size");
        CTX_REQUIRE(!store_load(0, meta0), "a freed store restored a state");

        return case_result::pass();
    }

private:
    bool partial;
};

// a recurrent state is cleared for a new sequence; a cell that holds NaN must not stay NaN after the clear
struct case_nan_clear : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "nan_clear"; }

    const char * description() const override {
        return "a new sequence in a cache filled with NaN decodes finite logits";
    }

    // the case sets its own fill
    bool uses_fill() const override { return false; }

    std::string skip_reason(model_run & mr) const override {
        if (!llama_model_is_recurrent(mr.model) || llama_model_is_hybrid(mr.model)) {
            return "a NaN fill would also reach the attention cache";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.fill = 0xff; // every float is NaN

        llama_context_ptr ctx = make_ctx(mr.model, mr.params, opts);
        if (!ctx) {
            return case_result::fail();
        }

        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, 8), "decode failed");
        CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, 0, 8), 8), "decode failed");

        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        CTX_REQUIRE(logits != nullptr, "missing logits");

        for (int i = 0; i < n_vocab; ++i) {
            CTX_REQUIRE(std::isfinite(logits[i]), "non-finite logit after the state was cleared");
        }

        return case_result::pass();
    }
};

// the shape of a served agent slot with an MTP draft (Q1158): one sequence whose context keeps rollback snapshots for
// the draft's verify batches, and which goes back to a checkpoint of its prompt prefix. With one sequence the slot
// finder has no second cell to trade places with, so it must never move a cell: a moved sequence keeps its final
// state but loses its rollback snapshots (llama.cpp #31656)
struct case_one_slot_no_swap : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "one_slot"; }

    const char * description() const override {
        return "one sequence with rollback snapshots: verify batches, rollbacks and a prefix restore move no cell";
    }

    std::string skip_reason(model_run & mr) const override {
        if (!llama_model_is_recurrent(mr.model) && !llama_model_is_hybrid(mr.model)) {
            return "no recurrent state";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;
        constexpr uint32_t  n_draft  = 3; // drafted tokens per verify batch

        ctx_opts opts;
        opts.n_batch   = 64;
        opts.n_ubatch  = 64;
        opts.n_seq_max = 1;
        opts.n_rs_seq  = n_draft;

        llama_context_ptr ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }
        if (llama_n_rs_seq(ctx.get()) < n_draft) {
            return case_result::skip("n_rs_seq is disabled");
        }

        llama_memory_t mem = llama_get_memory(ctx.get());

        // the prompt prefix and its checkpoint, as the server takes it (the recurrent state only)
        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix), "the prefix decode failed");

        std::vector<uint8_t> ckpt;
        CTX_REQUIRE(get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, ckpt), "the checkpoint was not saved");

        // verify batches of the sampled token and n_draft drafted ones, of which the last n_reject are rejected
        const auto verify_steps = [&](llama_pos pos) -> std::string {
            for (const uint32_t n_reject : { 0u, 1u, n_draft, 2u, 0u, n_draft }) {
                const llama_pos pos_end = pos + 1 + (llama_pos) n_draft;
                if (!decode_gen(ctx.get(), n_vocab, 0, pos, pos_end)) {
                    return "a verify batch failed at position " + std::to_string(pos);
                }
                if (n_reject > 0 && !llama_memory_seq_rm(mem, 0, pos_end - (llama_pos) n_reject, -1)) {
                    return "a rollback of " + std::to_string(n_reject) + " tokens was refused at position " + std::to_string(pos);
                }
                pos = pos_end - (llama_pos) n_reject;
            }
            return "";
        };

        std::string err = verify_steps(n_prefix);
        CTX_REQUIRE(err.empty(), err);

        // back to the prefix, as the server restores a checkpoint: its state, then the positions after it removed
        CTX_REQUIRE(set_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, ckpt), "the checkpoint was not restored");
        CTX_REQUIRE(llama_memory_seq_rm(mem, 0, n_prefix, -1), "the positions after the checkpoint were not removed");

        err = verify_steps(n_prefix);
        CTX_REQUIRE(err.empty(), err);

        const uint64_t n_swaps = llama_memory_recurrent_n_swaps(ctx.get());
        CTX_REQUIRE(n_swaps == 0, "the slot finder moved " + std::to_string(n_swaps) + " cells of a single sequence");

        return case_result::pass();
    }
};

// C217: a state saved into a device store inside a decode call (llama_state_seq_store_at), at the end of the micro-batch
// that ends where a call would have been cut, is the state of the calls cut there, byte for byte: the call cuts its
// micro-batches as those calls are cut (llama_set_ubatch_cuts, n_keep_tail of the rollback snapshots too), so it computes
// what they compute. Prompt [0, 60) in micro-batches of 16; the cut calls end at 17 and 34. Without rollback snapshots
// they take the one-token micro-batches [16, 17) and [33, 34), which round a recurrent state differently from longer
// ones; with snapshots for 3 drafted tokens they take 13 + 4 and 13 + 4 tokens (a call's last 4 kept together), where the
// cuts alone, without that rule, would take one-token micro-batches again. The controls report whether one call without
// cuts, and with snapshots the cuts without the rule (cuts at 16, 17, 33, 34), end elsewhere
struct case_store_at : ctx_test {
    explicit case_store_at(bool partial_) : partial(partial_) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return partial ? "store_at_p" : "store_at"; }

    const char * description() const override {
        return partial ? "a partial state stored inside a call at a cut is the cut calls' state, byte for byte"
                       : "a whole state stored inside a call at a cut is the cut calls' state, byte for byte";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prompt = 60;
        const std::vector<llama_pos> cuts = { 17, 34 };

        const llama_state_seq_flags flags = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;

        llama_tokens tokens;
        for (llama_pos pos = 0; pos < n_prompt; ++pos) {
            tokens.push_back(gen_token(n_vocab, 0, pos));
        }

        std::string report;

        // without and with rollback snapshots (n_keep_tail = 4 cuts the cut calls' micro-batches differently)
        for (const uint32_t n_rs : { 0u, 3u }) {
            ctx_opts opts;
            opts.n_ctx     = 256;
            opts.n_batch   = 64;
            opts.n_ubatch  = 16;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = n_rs;

            auto ctx_ref  = mr.ctx(opts);
            auto ctx_at   = mr.ctx(opts);
            auto ctx_cut  = mr.ctx(opts);
            auto ctx_one  = mr.ctx(opts);
            auto ctx_rule = mr.ctx(opts);
            if (!ctx_ref || !ctx_at || !ctx_cut || !ctx_one || !ctx_rule) {
                return case_result::fail();
            }
            if (n_rs > 0 && llama_n_rs_seq(ctx_ref.get()) < n_rs) {
                report += " n_rs_seq " + std::to_string(n_rs) + " off;";
                continue;
            }
            const std::string tag = "n_rs_seq " + std::to_string(n_rs) + ": ";

            const auto pos_range = [](llama_context * ctx) {
                llama_memory_t mem = llama_get_memory(ctx);
                return std::make_pair(llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0));
            };

            // the reference: calls cut at each cut, the state and positions after each, the end state and last logits
            std::vector<std::vector<uint8_t>> host;
            std::vector<std::pair<llama_pos, llama_pos>> ranges;
            {
                llama_pos p0 = 0;
                for (const llama_pos c : cuts) {
                    CTX_REQUIRE(decode_seq(ctx_ref.get(), tokens, p0, c, 0, false), tag + "reference decode failed");
                    host.emplace_back();
                    CTX_REQUIRE(get_seq_state(ctx_ref.get(), 0, flags, host.back()), tag + "reference save failed");
                    ranges.push_back(pos_range(ctx_ref.get()));
                    p0 = c;
                }
                CTX_REQUIRE(decode_seq(ctx_ref.get(), tokens, p0, n_prompt, 0, true), tag + "reference decode failed");
            }
            std::vector<uint8_t> host_end;
            std::vector<float>   logits_end;
            CTX_REQUIRE(get_seq_state(ctx_ref.get(), 0, flags, host_end), tag + "reference save failed");
            CTX_REQUIRE(get_current_logits(ctx_ref.get(), logits_end), tag + "reference logits missing");

            // the reference again from its state at the first cut, restored from the host as the server restores a
            // checkpoint (the cells after a restore can sit elsewhere than in the unbroken run, so a restore is compared
            // with a restore)
            std::vector<uint8_t> host_rst;
            std::vector<float>   logits_rst;
            CTX_REQUIRE(set_seq_state(ctx_ref.get(), 0, flags, host[0]) && llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, cuts[0], -1),
                        tag + "the reference's restore failed");
            CTX_REQUIRE(decode_seq(ctx_ref.get(), tokens, cuts[0], cuts[1], 0, false) && decode_seq(ctx_ref.get(), tokens, cuts[1], n_prompt, 0, true),
                        tag + "the reference's decode after its restore failed");
            CTX_REQUIRE(get_seq_state(ctx_ref.get(), 0, flags, host_rst) && get_current_logits(ctx_ref.get(), logits_rst),
                        tag + "the reference's state after its restore was not read");

            const auto same_as = [&](llama_context * ctx, const std::vector<uint8_t> & want_state, const std::vector<float> & want_logits) {
                std::vector<uint8_t> state;
                std::vector<float>   logits;
                return get_seq_state(ctx, 0, flags, state) && get_current_logits(ctx, logits) &&
                    state == want_state && logits.size() == want_logits.size() &&
                    memcmp(logits.data(), want_logits.data(), logits.size()*sizeof(float)) == 0;
            };
            const auto same_end = [&](llama_context * ctx) {
                return same_as(ctx, host_end, logits_end);
            };

            // one call with a store fill at each cut
            llama_context * lctx = ctx_at.get();
            for (size_t k = 0; k < cuts.size(); ++k) {
                llama_state_seq_store_at(lctx, 0, (int32_t) k, (uint32_t) cuts[k], flags);
            }
            CTX_REQUIRE(decode_seq(lctx, tokens, 0, n_prompt, 0, true), tag + "the call with fills failed");

            CTX_REQUIRE(same_end(lctx), tag + "the call with fills ends in another state or other logits than the cut calls");

            std::vector<std::vector<uint8_t>> blobs(cuts.size());
            for (size_t k = 0; k < cuts.size(); ++k) {
                llama_pos pmin = -2;
                llama_pos pmax = -2;
                const size_t n = llama_state_seq_store_at_get(lctx, nullptr, 0, 0, (int32_t) k, &pmin, &pmax);
                CTX_REQUIRE(n > 0, tag + "no fill at " + std::to_string(cuts[k]));
                blobs[k].resize(n);
                CTX_REQUIRE(llama_state_seq_store_at_get(lctx, blobs[k].data(), n, 0, (int32_t) k, nullptr, nullptr) == n, tag + "the blob did not copy");
                CTX_REQUIRE(pmin == ranges[k].first && pmax == ranges[k].second,
                        tag + "positions at " + std::to_string(cuts[k]) + ": " + std::to_string(pmin) + ".." + std::to_string(pmax) +
                        " against " + std::to_string(ranges[k].first) + ".." + std::to_string(ranges[k].second));

                std::vector<uint8_t> copy(llama_state_seq_store_get_size_host(lctx, 0, (int32_t) k));
                CTX_REQUIRE(!copy.empty() &&
                        llama_state_seq_store_get_data_host(lctx, blobs[k].data(), n, copy.data(), copy.size(), 0, (int32_t) k) == copy.size(),
                        tag + "the host copy of the fill at " + std::to_string(cuts[k]) + " failed");
                CTX_REQUIRE(blobs_equal(copy, host[k]), tag + "the fill at " + std::to_string(cuts[k]) + " is not the cut calls' state");
            }

            // the first fill restores, and the cut calls from there end as the reference does
            CTX_REQUIRE(llama_state_seq_set_data_store(lctx, blobs[0].data(), blobs[0].size(), 0, 0, flags) == blobs[0].size() &&
                        llama_memory_seq_rm(llama_get_memory(lctx), 0, cuts[0], -1), tag + "the restore of the first fill failed");
            CTX_REQUIRE(decode_seq(lctx, tokens, cuts[0], cuts[1], 0, false) && decode_seq(lctx, tokens, cuts[1], n_prompt, 0, true),
                        tag + "the decode after the restore failed");
            CTX_REQUIRE(same_as(lctx, host_rst, logits_rst), tag + "the restored fill does not continue as the reference's restored state");

            // a request the next call cannot take leaves no result, and nothing is left for the call after
            CTX_REQUIRE(llama_state_seq_store_at_get(lctx, nullptr, 0, 0, 0, nullptr, nullptr) == 0, tag + "a fill result outlived its call");

            // the cuts alone: the same micro-batches, the same end
            const uint32_t ucuts[] = { (uint32_t) cuts[0], (uint32_t) cuts[1] };
            llama_set_ubatch_cuts(ctx_cut.get(), ucuts, 2);
            CTX_REQUIRE(decode_seq(ctx_cut.get(), tokens, 0, n_prompt, 0, true), tag + "the cut call failed");
            llama_set_ubatch_cuts(ctx_cut.get(), nullptr, 0);
            CTX_REQUIRE(same_end(ctx_cut.get()), tag + "the call with cuts ends in another state than the cut calls");

            // the control: one call without cuts takes other micro-batches (reported, not required)
            CTX_REQUIRE(decode_seq(ctx_one.get(), tokens, 0, n_prompt, 0, true), tag + "the control call failed");
            report += " " + tag + (same_end(ctx_one.get()) ? "an uncut call ends the same;" : "an uncut call ends elsewhere;");
            if (n_rs > 0) {
                const uint32_t rcuts[] = { 16, 17, 33, 34 };
                llama_set_ubatch_cuts(ctx_rule.get(), rcuts, 4);
                CTX_REQUIRE(decode_seq(ctx_rule.get(), tokens, 0, n_prompt, 0, true), tag + "the control call without the rule failed");
                llama_set_ubatch_cuts(ctx_rule.get(), nullptr, 0);
                report += std::string(" cuts without the rule end ") + (same_end(ctx_rule.get()) ? "the same;" : "elsewhere;");
            }
        }

        TLOG_INF("%s:%s\n", name(), report.c_str());

        return case_result::pass();
    }

private:
    bool partial;
};

// C907: a state filled into a device store between two decode calls without waiting for the first one
// (llama_state_seq_get_data_store_nowait, the server's LLAMA_SERVER_CKPT_NOWAIT):
// - behind a call whose work is still queued: the same blob as the waiting fill (llama_state_seq_get_data_store)
//   gives, and the store keeps that call's end after a later call has changed the live state (its host copy is the
//   host state taken at that end, byte for byte)
// - its restore continues as the host state's restore, bit for bit
// - with nothing queued (after the outputs were read) it fills as the waiting fill does
struct case_store_nowait : ctx_test {
    explicit case_store_nowait(bool partial_) : partial(partial_) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return partial ? "store_nw_p" : "store_nw"; }

    const char * description() const override {
        return partial ? "partial states filled into device stores behind a queued call restore as from the host"
                       : "whole states filled into device stores behind a queued call restore as from the host";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prompt = 24;
        constexpr llama_pos n_cont   = 6;

        const llama_state_seq_flags flags = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;

        ctx_opts opts;
        opts.n_ctx     = 256;
        opts.n_seq_max = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_context * lctx = ctx.get();

        using run_logits = std::vector<std::vector<float>>;

        // decode [p0, p1) of seq 0 one token at a time, with the logits after each
        const auto run_seq = [&](llama_pos p0, llama_pos p1, run_logits & out) {
            out.clear();
            for (llama_pos pos = p0; pos < p1; ++pos) {
                std::vector<float> logits;
                if (!decode_one(lctx, gen_token(n_vocab, 0, pos), pos, 0) || !get_current_logits(lctx, logits)) {
                    return false;
                }
                out.push_back(std::move(logits));
            }
            return true;
        };

        const auto bitwise_equal = [](const run_logits & a, const run_logits & b) {
            if (a.size() != b.size()) {
                return false;
            }
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size()*sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };

        const auto trim = [&](llama_pos p) {
            return llama_memory_seq_rm(llama_get_memory(lctx), 0, p, -1);
        };

        const auto store_save = [&](int32_t store, bool nowait, std::vector<uint8_t> & meta) {
            meta.resize(llama_state_seq_get_size_ext(lctx, 0, flags | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            const size_t n = nowait ? llama_state_seq_get_data_store_nowait(lctx, meta.data(), meta.size(), 0, store, flags)
                                    : llama_state_seq_get_data_store       (lctx, meta.data(), meta.size(), 0, store, flags);
            return n == meta.size();
        };

        const auto store_load = [&](int32_t store, const std::vector<uint8_t> & meta) {
            return llama_state_seq_set_data_store(lctx, meta.data(), meta.size(), 0, store, flags) == meta.size();
        };

        const auto store_copy = [&](int32_t store, const std::vector<uint8_t> & meta, std::vector<uint8_t> & out) {
            out.resize(llama_state_seq_store_get_size_host(lctx, 0, store));
            return !out.empty() &&
                llama_state_seq_store_get_data_host(lctx, meta.data(), meta.size(), out.data(), out.size(), 0, store) == out.size();
        };

        // the prompt in one call whose outputs are not read, and the fill behind it
        CTX_REQUIRE(decode_gen(lctx, n_vocab, 0, 0, n_prompt), "prompt decode failed");
        std::vector<uint8_t> meta0;
        CTX_REQUIRE(store_save(0, true, meta0), "the no-wait fill of store 0 failed");

        // the same state on the host, and in store 1 by the waiting fill
        std::vector<uint8_t> host0;
        std::vector<uint8_t> meta1;
        CTX_REQUIRE(get_seq_state(lctx, 0, flags, host0), "host save failed");
        CTX_REQUIRE(store_save(1, false, meta1), "the waiting fill of store 1 failed");
        CTX_REQUIRE(blobs_equal(meta0, meta1), "the no-wait fill returned another blob than the waiting fill");
        TLOG_INF("%s: host state %zu bytes, store blob %zu bytes, store %zu bytes\n", __func__,
                host0.size(), meta0.size(), llama_state_seq_store_get_size_host(lctx, 0, 0) - meta0.size());

        // a later call, its outputs not read either: store 0 keeps the prompt's end
        CTX_REQUIRE(decode_gen(lctx, n_vocab, 0, n_prompt, n_prompt + n_cont), "continuation decode failed");
        std::vector<uint8_t> copy0;
        CTX_REQUIRE(store_copy(0, meta0, copy0), "host copy of store 0 failed");
        CTX_REQUIRE(blobs_equal(host0, copy0), "the host copy of store 0 differs from the host state at the prompt's end");

        run_logits from_host;
        run_logits from_store;
        CTX_REQUIRE(set_seq_state(lctx, 0, flags, host0) && trim(n_prompt), "host restore failed");
        CTX_REQUIRE(run_seq(n_prompt, n_prompt + n_cont, from_host), "decode after the host restore failed");
        CTX_REQUIRE(store_load(0, meta0) && trim(n_prompt), "store 0 restore failed");
        CTX_REQUIRE(run_seq(n_prompt, n_prompt + n_cont, from_store), "decode after the store restore failed");
        CTX_REQUIRE(bitwise_equal(from_host, from_store), "the no-wait store continues with other logits than the host state");

        // nothing queued now (the last outputs were read): the no-wait fill is the waiting one
        std::vector<uint8_t> host2;
        std::vector<uint8_t> meta2;
        std::vector<uint8_t> copy2;
        CTX_REQUIRE(get_seq_state(lctx, 0, flags, host2), "host save 2 failed");
        CTX_REQUIRE(store_save(2, true, meta2), "the no-wait fill of store 2 failed");
        CTX_REQUIRE(store_copy(2, meta2, copy2), "host copy of store 2 failed");
        CTX_REQUIRE(blobs_equal(host2, copy2), "the host copy of store 2 differs from the host state");

        return case_result::pass();
    }

private:
    bool partial;
};

// C1119: the fork's checkpoints of a state whose last micro-batch is still pending. With LLAMA_RS_REPLAY=1 (upstream's
// replay, #31669) a micro-batch of 2 to n_rs_seq + 1 tokens leaves its delta-net inputs pending (each cell's rs_pend and
// its spk, spv and spgb rows) for the next micro-batch to replay, and a rollback keeps part of them. Unset, the same
// steps leave the snapshot form's state. A verify of four tokens with two accepted, as an MTP step leaves it, then:
// - the state filled into a device store without waiting, behind the verify (llama_state_seq_get_data_store_nowait),
//   and with waiting (llama_state_seq_get_data_store) restores as from the host, bit for bit, and the host restore
//   continues as a context that never restored, bit for bit; each store's host copy is the host blob, byte for byte
// - an in-call fill (llama_state_seq_store_at) at the end of a pending micro-batch is the state of a call that ended
//   there, byte for byte, and its restore continues as that call's restored state, bit for bit
// A checkpoint that drops the pending rows or their count restores a state that replays other tokens (or none)
struct case_store_pending : ctx_test {
    explicit case_store_pending(bool partial_) : partial(partial_) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return partial ? "store_pend_p" : "store_pend"; }

    const char * description() const override {
        return partial ? "partial states with a pending verify in device stores and in-call fills restore as from the host"
                       : "whole states with a pending verify in device stores and in-call fills restore as from the host";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_rs     = 3; // an MTP draft of three: verify micro-batches of four tokens
        constexpr llama_pos n_prompt = 20;
        constexpr llama_pos n_verify = 4;
        constexpr llama_pos n_keep   = 2; // the verify's tokens kept by the rollback
        constexpr llama_pos n_cont   = 6;

        const llama_pos p_keep = n_prompt + n_keep; // the first position after the kept tokens
        const llama_pos p_cut  = p_keep + n_verify; // the in-call fill's cut

        const llama_state_seq_flags flags = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;

        ctx_opts opts;
        opts.n_ctx     = 256;
        opts.n_batch   = 64;
        opts.n_ubatch  = 16;
        opts.n_seq_max = 1;
        opts.n_rs_seq  = n_rs;

        auto ctx     = mr.ctx(opts);
        auto ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }
        if (llama_n_rs_seq(ctx.get()) < n_rs) {
            return case_result::skip("n_rs_seq is disabled");
        }

        llama_tokens tokens;
        for (llama_pos pos = 0; pos < p_cut + n_cont; ++pos) {
            tokens.push_back(gen_token(n_vocab, 0, pos));
        }

        llama_context * lctx = ctx.get();

        using run_logits = std::vector<std::vector<float>>;

        // decode [p0, p1) of seq 0 one token at a time, with the logits after each
        const auto run_seq = [&](llama_context * c, llama_pos p0, llama_pos p1, run_logits & out) {
            out.clear();
            for (llama_pos pos = p0; pos < p1; ++pos) {
                std::vector<float> logits;
                if (!decode_one(c, tokens[pos], pos, 0) || !get_current_logits(c, logits)) {
                    return false;
                }
                out.push_back(std::move(logits));
            }
            return true;
        };

        const auto bitwise_equal = [](const run_logits & a, const run_logits & b) {
            if (a.size() != b.size() || a.empty()) {
                return false;
            }
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size()*sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };

        const auto nmse = [](const run_logits & a, const run_logits & b) {
            logits_diff diff;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                diff.add(a[i].data(), b[i].data(), std::min(a[i].size(), b[i].size()));
            }
            return diff.nmse();
        };

        // as the server restores a checkpoint at p: its state, then the positions from p on removed
        const auto trim = [&](llama_context * c, llama_pos p) {
            return llama_memory_seq_rm(llama_get_memory(c), 0, p, -1);
        };

        const auto store_save = [&](int32_t store, bool nowait, std::vector<uint8_t> & meta) {
            meta.resize(llama_state_seq_get_size_ext(lctx, 0, flags | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
            const size_t n = nowait ? llama_state_seq_get_data_store_nowait(lctx, meta.data(), meta.size(), 0, store, flags)
                                    : llama_state_seq_get_data_store       (lctx, meta.data(), meta.size(), 0, store, flags);
            return n > 0 && n == meta.size();
        };

        const auto store_load = [&](int32_t store, const std::vector<uint8_t> & meta) {
            return llama_state_seq_set_data_store(lctx, meta.data(), meta.size(), 0, store, flags) == meta.size();
        };

        const auto store_copy = [&](int32_t store, const std::vector<uint8_t> & meta, std::vector<uint8_t> & out) {
            out.resize(llama_state_seq_store_get_size_host(lctx, 0, store));
            return !out.empty() &&
                llama_state_seq_store_get_data_host(lctx, meta.data(), meta.size(), out.data(), out.size(), 0, store) == out.size();
        };

        // the prompt, then a verify of four tokens of which the rollback keeps two (its outputs are not read, so the
        // verify can still be queued when the no-wait fill below runs)
        const auto verify_step = [&](llama_context * c) {
            return decode_seq(c, tokens, 0, n_prompt, 0, false) &&
                   decode_seq(c, tokens, n_prompt, n_prompt + n_verify, 0, true) &&
                   trim(c, p_keep);
        };
        CTX_REQUIRE(verify_step(lctx), "the verify step or its rollback failed");

        // the checkpoint after the rollback: in store 1 without waiting, on the host, and in store 0 with waiting
        std::vector<uint8_t> meta1;
        std::vector<uint8_t> host0;
        std::vector<uint8_t> meta0;
        CTX_REQUIRE(store_save(1, true,  meta1), "the no-wait fill of store 1 failed");
        CTX_REQUIRE(get_seq_state(lctx, 0, flags, host0), "host save failed");
        CTX_REQUIRE(store_save(0, false, meta0), "the fill of store 0 failed");

        std::vector<uint8_t> copy0;
        std::vector<uint8_t> copy1;
        CTX_REQUIRE(store_copy(0, meta0, copy0), "host copy of store 0 failed");
        CTX_REQUIRE(blobs_equal(host0, copy0), "the host copy of store 0 differs from the host state");
        CTX_REQUIRE(store_copy(1, meta1, copy1), "host copy of store 1 failed");
        CTX_REQUIRE(blobs_equal(host0, copy1), "the host copy of store 1 differs from the host state");

        // the live continuation, then each checkpoint restored and continued
        run_logits live;
        run_logits from_host;
        run_logits from_store;
        run_logits from_nowait;
        CTX_REQUIRE(run_seq(lctx, p_keep, p_keep + n_cont, live), "the live continuation failed");

        CTX_REQUIRE(set_seq_state(lctx, 0, flags, host0) && trim(lctx, p_keep), "host restore failed");
        CTX_REQUIRE(run_seq(lctx, p_keep, p_keep + n_cont, from_host), "decode after the host restore failed");

        CTX_REQUIRE(store_load(0, meta0) && trim(lctx, p_keep), "store 0 restore failed");
        CTX_REQUIRE(run_seq(lctx, p_keep, p_keep + n_cont, from_store), "decode after the store 0 restore failed");

        CTX_REQUIRE(store_load(1, meta1) && trim(lctx, p_keep), "store 1 restore failed");
        CTX_REQUIRE(run_seq(lctx, p_keep, p_keep + n_cont, from_nowait), "decode after the store 1 restore failed");

        CTX_REQUIRE(bitwise_equal(from_host, from_store),  "the store 0 restore continues with other logits than the host restore");
        CTX_REQUIRE(bitwise_equal(from_host, from_nowait), "the store 1 restore continues with other logits than the host restore");
        TLOG_INF("%s: restore vs the live state, nmse = %.3e\n", __func__, nmse(live, from_host));
        CTX_REQUIRE(nmse(live, from_host) <= NMSE_THRESHOLD, "the restored state does not follow the live one");

        // the live continuation of a context that never restored, bit for bit (as case_rollback compares a restore
        // into a fresh context): on the small random models a few dropped pending tokens can move the logits by less
        // than the threshold above
        run_logits live_ref;
        CTX_REQUIRE(verify_step(ctx_ref.get()), "the reference's verify step failed");
        CTX_REQUIRE(run_seq(ctx_ref.get(), p_keep, p_keep + n_cont, live_ref), "the reference's live continuation failed");
        CTX_REQUIRE(bitwise_equal(live_ref, from_host), "the restored state does not continue as a live one, bit for bit");

        // the in-call fill: from the checkpoint, one call of the next n_verify tokens and n_cont more, filled after the
        // first n_verify (a micro-batch of four: it replays the two kept tokens and stays pending). The reference: the
        // same restore, then calls ending at the cut and at the end, and its state at the cut restored and continued
        std::vector<uint8_t> host_cut;
        std::vector<float>   logits_end;
        run_logits           ref_rst;
        CTX_REQUIRE(set_seq_state(ctx_ref.get(), 0, flags, host0) && trim(ctx_ref.get(), p_keep), "the reference's restore failed");
        CTX_REQUIRE(decode_seq(ctx_ref.get(), tokens, p_keep, p_cut, 0, false), "the reference's call to the cut failed");
        CTX_REQUIRE(get_seq_state(ctx_ref.get(), 0, flags, host_cut), "the reference's state at the cut was not read");
        CTX_REQUIRE(decode_seq(ctx_ref.get(), tokens, p_cut, p_cut + n_cont, 0, true) && get_current_logits(ctx_ref.get(), logits_end),
                    "the reference's call to the end failed");
        CTX_REQUIRE(set_seq_state(ctx_ref.get(), 0, flags, host_cut) && trim(ctx_ref.get(), p_cut), "the reference's restore at the cut failed");
        CTX_REQUIRE(run_seq(ctx_ref.get(), p_cut, p_cut + n_cont, ref_rst), "the reference's decode after its restore at the cut failed");

        CTX_REQUIRE(set_seq_state(lctx, 0, flags, host0) && trim(lctx, p_keep), "the restore before the call with a fill failed");
        llama_state_seq_store_at(lctx, 0, 2, (uint32_t) n_verify, flags);
        CTX_REQUIRE(decode_seq(lctx, tokens, p_keep, p_cut + n_cont, 0, true), "the call with a fill failed");

        std::vector<float> logits_at;
        CTX_REQUIRE(get_current_logits(lctx, logits_at) && logits_at.size() == logits_end.size() &&
                    memcmp(logits_at.data(), logits_end.data(), logits_at.size()*sizeof(float)) == 0,
                    "the call with a fill ends with other logits than the cut calls");

        std::vector<uint8_t> blob2(llama_state_seq_store_at_get(lctx, nullptr, 0, 0, 2, nullptr, nullptr));
        CTX_REQUIRE(!blob2.empty() && llama_state_seq_store_at_get(lctx, blob2.data(), blob2.size(), 0, 2, nullptr, nullptr) == blob2.size(),
                    "no fill at the cut");
        std::vector<uint8_t> copy2;
        CTX_REQUIRE(store_copy(2, blob2, copy2), "host copy of the fill failed");
        CTX_REQUIRE(blobs_equal(copy2, host_cut), "the fill at the cut is not the state of a call that ended there");

        run_logits from_fill;
        CTX_REQUIRE(store_load(2, blob2) && trim(lctx, p_cut), "the restore of the fill failed");
        CTX_REQUIRE(run_seq(lctx, p_cut, p_cut + n_cont, from_fill), "decode after the restore of the fill failed");
        CTX_REQUIRE(bitwise_equal(from_fill, ref_rst), "the restored fill does not continue as the reference's restored state");

        const char * replay = getenv("LLAMA_RS_REPLAY");
        TLOG_INF("%s: LLAMA_RS_REPLAY=%s, state %zu bytes, restore vs live nmse %.3e\n", __func__,
                replay ? replay : "", host0.size(), nmse(live, from_host));

        return case_result::pass();
    }

private:
    bool partial;
};

// C624: a lookahead step (LLAMA_SPEC_LOOKAHEAD in the server) verifies a window of four tokens and a guessed second
// window in one call, cut after the first, where an in-call fill stores the state with LLAMA_STATE_SEQ_FLAGS_ROLLBACK.
// - the call's first four rows are the logits of the first window decoded alone, bit for bit (the cut and the second
//   micro-batch change nothing before them)
// - a miss (0 to 3 of the first window's drafts kept): the store restored, the first window rolled back to its kept
//   tokens, and the context continues as one that decoded the first window alone and rolled it back, bit for bit
// - restored without the flag, the same rollback is refused (the store then holds no rollback rows or depth)
// - a hit (the second window partly kept): no restore, the rollback inside the second window, and the context continues
//   as one that decoded the two windows in two calls, bit for bit
// With LLAMA_RS_REPLAY unset the flag carries the n_rs_seq rollback rows, set it carries the rollback depth of the
// pending tokens
struct case_lookahead : ctx_test {
    explicit case_lookahead(bool partial_) : partial(partial_) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return partial ? "lookahead_p" : "lookahead"; }

    const char * description() const override {
        return partial ? "a lookahead call's in-call store (partial states) rolls a missed guess back to the first window"
                       : "a lookahead call's in-call store (whole states) rolls a missed guess back to the first window";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_rs     = 3; // an MTP draft of three: windows of four tokens
        constexpr llama_pos n_win    = 4;
        constexpr llama_pos n_prompt = 20;
        constexpr llama_pos n_cont   = 5;
        constexpr int32_t   store    = 5;

        const llama_pos p_win  = n_prompt;          // the first window
        const llama_pos p_next = n_prompt + n_win;  // the guessed second window
        const llama_pos p_end  = p_next + n_win;

        const llama_state_seq_flags flags    = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
        const llama_state_seq_flags flags_rb = flags | LLAMA_STATE_SEQ_FLAGS_ROLLBACK;

        ctx_opts opts;
        opts.n_ctx     = 256;
        opts.n_batch   = 64;
        opts.n_ubatch  = 16;
        opts.n_seq_max = 1;
        opts.n_rs_seq  = n_rs;

        auto ctx     = mr.ctx(opts);
        auto ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }
        if (llama_n_rs_seq(ctx.get()) < n_rs) {
            return case_result::skip("n_rs_seq is disabled");
        }
        // the DSV4 cache keeps its own rollback (llama-kv-cache-dsv4), which LLAMA_STATE_SEQ_FLAGS_ROLLBACK does not carry
        char arch[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch, sizeof(arch));
        if (strcmp(arch, "deepseek4") == 0 || strcmp(arch, "deepseek41") == 0) {
            return case_result::skip("the DSV4 cache's rollback does not travel with a stored state");
        }

        llama_context * lctx = ctx.get();
        llama_context * rctx = ctx_ref.get();

        llama_tokens tokens;
        for (llama_pos pos = 0; pos < p_end + n_cont + 8; ++pos) {
            tokens.push_back(gen_token(n_vocab, 0, pos));
        }

        using run_logits = std::vector<std::vector<float>>;

        // [p0, p1) of seq 0 in one call, the logits of every row
        const auto decode_all = [&](llama_context * c, llama_pos p0, llama_pos p1, run_logits & out) {
            common_batch batch(c);
            for (llama_pos pos = p0; pos < p1; ++pos) {
                batch.add(tokens[pos], pos, 0, true);
            }
            if (llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
            out.clear();
            for (int32_t i = 0; i < (int32_t) (p1 - p0); ++i) {
                const float * l = llama_get_logits_ith(c, i);
                if (l == nullptr) {
                    return false;
                }
                out.emplace_back(l, l + n_vocab);
            }
            return true;
        };

        // the continuation from p, one token at a time (the kept tokens' successors, as the server decodes them)
        const auto run_seq = [&](llama_context * c, llama_pos p, run_logits & out) {
            out.clear();
            for (llama_pos pos = p; pos < p + n_cont; ++pos) {
                std::vector<float> logits;
                if (!decode_one(c, tokens[pos], pos, 0) || !get_current_logits(c, logits)) {
                    return false;
                }
                out.push_back(std::move(logits));
            }
            return true;
        };

        const auto bitwise_equal = [](const run_logits & a, size_t a0, const run_logits & b, size_t b0, size_t n) {
            if (a.size() < a0 + n || b.size() < b0 + n || n == 0) {
                return false;
            }
            for (size_t i = 0; i < n; ++i) {
                if (a[a0 + i].size() != b[b0 + i].size() ||
                    memcmp(a[a0 + i].data(), b[b0 + i].data(), a[a0 + i].size()*sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };

        const auto trim = [&](llama_context * c, llama_pos p) {
            return llama_memory_seq_rm(llama_get_memory(c), 0, p, -1);
        };

        const auto prompt = [&](llama_context * c) {
            llama_memory_clear(llama_get_memory(c), true);
            return decode_seq(c, tokens, 0, n_prompt, 0, false);
        };

        // the lookahead call: both windows, the state stored after the first (with or without the rollback flag)
        const auto lookahead_call = [&](llama_state_seq_flags f, run_logits & out, std::vector<uint8_t> & blob) {
            llama_state_seq_store_at(lctx, 0, store, (uint32_t) n_win, f);
            if (!decode_all(lctx, p_win, p_end, out)) {
                return false;
            }
            blob.resize(llama_state_seq_store_at_get(lctx, nullptr, 0, 0, store, nullptr, nullptr));
            return !blob.empty() &&
                llama_state_seq_store_at_get(lctx, blob.data(), blob.size(), 0, store, nullptr, nullptr) == blob.size();
        };

        const auto restore = [&](llama_state_seq_flags f, const std::vector<uint8_t> & blob) {
            return llama_state_seq_set_data_store(lctx, blob.data(), blob.size(), 0, store, f) == blob.size();
        };

        int n_checked = 0;

        // misses: the first window keeps 1 to 4 of its tokens (0 to 3 drafts); the reference decodes it alone
        for (llama_pos n_keep = 1; n_keep <= n_win; ++n_keep) {
            const llama_pos p_keep = p_win + n_keep;

            run_logits la;
            run_logits win_ref;
            run_logits cont;
            run_logits cont_ref;
            std::vector<uint8_t> blob;

            CTX_REQUIRE(prompt(lctx) && lookahead_call(flags_rb, la, blob), "the lookahead call failed");
            CTX_REQUIRE(prompt(rctx) && decode_all(rctx, p_win, p_next, win_ref), "the reference's window failed");
            CTX_REQUIRE(bitwise_equal(la, 0, win_ref, 0, n_win), "the lookahead call's first window has other logits than the window alone");

            CTX_REQUIRE(restore(flags_rb, blob), "the restore of the store failed");
            CTX_REQUIRE(trim(lctx, p_keep), "the restored first window could not be rolled back");
            CTX_REQUIRE(trim(rctx, p_keep), "the reference's window could not be rolled back");
            CTX_REQUIRE(run_seq(lctx, p_keep, cont) && run_seq(rctx, p_keep, cont_ref), "a continuation failed");
            CTX_REQUIRE(bitwise_equal(cont, 0, cont_ref, 0, n_cont), "the miss continues with other logits than the window alone");
            n_checked++;

            // without the flag the store holds the state after the first window but nothing to roll back into
            if (n_keep < n_win) {
                CTX_REQUIRE(prompt(lctx) && lookahead_call(flags, la, blob), "the lookahead call without the flag failed");
                CTX_REQUIRE(restore(flags, blob), "the restore without the flag failed");
                CTX_REQUIRE(!trim(lctx, p_keep), "a store without the flag was rolled back into its window");
            }
        }

        // hits: the second window keeps 1 to 4 of its tokens; the reference decodes the two windows in two calls
        for (llama_pos n_keep = 1; n_keep <= n_win; ++n_keep) {
            const llama_pos p_keep = p_next + n_keep;

            run_logits la;
            run_logits win_ref;
            run_logits next_ref;
            run_logits cont;
            run_logits cont_ref;
            std::vector<uint8_t> blob;

            CTX_REQUIRE(prompt(lctx) && lookahead_call(flags_rb, la, blob), "the lookahead call failed");
            CTX_REQUIRE(prompt(rctx) && decode_all(rctx, p_win, p_next, win_ref) && decode_all(rctx, p_next, p_end, next_ref),
                        "the reference's two windows failed");
            CTX_REQUIRE(bitwise_equal(la, n_win, next_ref, 0, n_win), "the lookahead call's second window has other logits than its own call");

            CTX_REQUIRE(n_keep == n_win || trim(lctx, p_keep), "the second window could not be rolled back");
            CTX_REQUIRE(n_keep == n_win || trim(rctx, p_keep), "the reference's second window could not be rolled back");
            CTX_REQUIRE(run_seq(lctx, p_keep, cont) && run_seq(rctx, p_keep, cont_ref), "a continuation failed");
            CTX_REQUIRE(bitwise_equal(cont, 0, cont_ref, 0, n_cont), "the hit continues with other logits than the two calls");
            n_checked++;
        }

        const char * replay = getenv("LLAMA_RS_REPLAY");
        TLOG_INF("%s: LLAMA_RS_REPLAY=%s, %d misses and hits continue bit for bit\n", __func__, replay ? replay : "", n_checked);

        return case_result::pass();
    }

private:
    bool partial;
};

// decode, clear the memory without wiping it and decode again: the first ubatch after the clear reads zeroed states, the
// next ones read the states in place. Compared token by token against a fresh context.
struct case_clear : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "clear"; }

    const char * description() const override {
        return "decoding after a memory clear matches a fresh context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx     = 64;
        opts.n_batch   = 32;
        opts.n_seq_max = 1;

        llama_context_ptr ctx     = mr.ctx(opts);
        llama_context_ptr ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }

        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, 16), "the prompt decode failed");

        llama_memory_clear(llama_get_memory(ctx.get()), false);

        for (llama_pos pos = 0; pos < 4; ++pos) {
            const llama_token tok = gen_token(n_vocab, 0, pos);

            std::vector<float> logits;
            std::vector<float> logits_ref;
            CTX_REQUIRE(decode_one(ctx.get(), tok, pos) && decode_one(ctx_ref.get(), tok, pos) &&
                        get_current_logits(ctx.get(), logits) && get_current_logits(ctx_ref.get(), logits_ref),
                    "the replay decode failed at pos " + std::to_string(pos));

            const logits_diff diff = compare_logits(logits.data(), logits_ref.data(), logits.size());
            CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                    "decoding after a clear differs from a fresh context at pos " + std::to_string(pos) +
                    " (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>());
    cases.push_back(std::make_unique<case_nan_clear>());
    cases.push_back(std::make_unique<case_state_store>(false));
    cases.push_back(std::make_unique<case_state_store>(true));
    cases.push_back(std::make_unique<case_one_slot_no_swap>());
    cases.push_back(std::make_unique<case_store_at>(false));
    cases.push_back(std::make_unique<case_store_at>(true));
    cases.push_back(std::make_unique<case_store_nowait>(false));
    cases.push_back(std::make_unique<case_store_nowait>(true));
    cases.push_back(std::make_unique<case_store_pending>(false));
    cases.push_back(std::make_unique<case_store_pending>(true));
    cases.push_back(std::make_unique<case_lookahead>(false));
    cases.push_back(std::make_unique<case_lookahead>(true));
    cases.push_back(std::make_unique<case_clear>());

    return cases;
}
