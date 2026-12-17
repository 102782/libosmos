// the model a GPU test reads: ds1017 (ISTA-DASLab's GSQ-RCO, ~/models/ds1017) where it is, else unsloth's UD-IQ1_M
// (~/Models/ds1017/UD-IQ1_M: its own types by layer - IQ1_S and IQ2_S among them, Q6_K attention, an F32 router;
// DESIGN.md, "UD-IQ1_M: the repack"). a test names its tensors for each
#pragma once
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" {  // test_weights' own (a test may include this first)
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
}
#include <utility>
#include <vector>

enum class TestModel { kNone, kGsq, kUd };

constexpr const char* kGsqFirst = "%s/models/ds1017/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf";
constexpr const char* kUdFirst = "%s/Models/ds1017/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf";
constexpr const char* kUd1214First = "%s/Models/osmos/ud-iq1_m-1214/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf";

// the first shard's path into path (n bytes), and which model it is; kNone (path empty) where none is readable.
// OSMOS_TEST_UD: another UD-IQ1_M set's first shard in its place (the MXFP8 Engram pack, say) - its tensors UD's
inline TestModel test_model(char* path, size_t n) {
  const char* home = std::getenv("HOME");
  if (const char* ud = std::getenv("OSMOS_TEST_UD")) {
    std::snprintf(path, n, "%s", ud);
    if (access(path, R_OK) == 0) {
      std::printf("  model: %s (OSMOS_TEST_UD)\n", path);
      return TestModel::kUd;
    }
    path[0] = '\0';
    return TestModel::kNone;
  }
  for (const auto& [fmt, which] : {std::pair{kGsqFirst, TestModel::kGsq}, std::pair{kUdFirst, TestModel::kUd},
                                   std::pair{kUd1214First, TestModel::kUd}}) {
    std::snprintf(path, n, fmt, home ? home : "");
    if (access(path, R_OK) == 0) {
      std::printf("  model: %s\n", path);
      return which;
    }
  }
  path[0] = '\0';
  return TestModel::kNone;
}

inline bool test_model_is_1214(const char* path) { return path && std::strstr(path, "1214") != nullptr; }

inline std::string test_engram_path(const char* path, TestModel which) {
  std::string dir(path);
  dir = dir.substr(0, dir.rfind('/') + 1);
  if (which == TestModel::kGsq) return dir + "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf";
  for (const char* name : {"DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file",
                           "DeepSeek-V4.1-Flash-1017-engram-MXFP8.gguf_file"}) {
    const std::string p = dir + name;
    if (access(p.c_str(), R_OK) == 0) return p;
  }
  return "";
}

inline Gguf* test_open_model(const char* path, TestModel which, char err[OSMOS_ERR]) {
  const bool ext_engram = which != TestModel::kGsq && !test_engram_path(path, which).empty();
  return gguf_open_model(path, ext_engram, err);
}

inline std::string test_dspark_dir(const char* path, TestModel which) {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
  std::vector<std::string> cand;
  if (path && path[0]) {
    std::string dir(path);
    const size_t sl = dir.rfind('/');
    if (sl != std::string::npos) cand.push_back(dir.substr(0, sl + 1) + "dspark");
  }
  if (which == TestModel::kGsq) cand.push_back(home + "/models/dspark");
  cand.push_back(home + "/Models/osmos/osmos-evo-1214-s/dspark");
  cand.push_back(home + "/Models/ds1017/dspark-iq2xs");
  for (const auto& d : cand)
    if (access((d + "/dspark.bin").c_str(), R_OK) == 0 && access((d + "/dspark.json").c_str(), R_OK) == 0) return d;
  return "";
}

// the test model's weights (and its GGUFs, for the caller to destroy after them): ds1017's Engram and 1214's external
// MXFP8 Engram are files of their own, bundled UD-IQ1_M's in its shards. NULL where they do not load
inline Weights* test_weights(const char* path, TestModel which, Gguf** g, Gguf** eg) {
  char err[OSMOS_ERR] = "", werr[OSMOS_ERR] = "";
  const std::string egp = test_engram_path(path, which);
  *g = test_open_model(path, which, err);
  *eg = !egp.empty() ? gguf_header(egp.c_str(), err) : nullptr;
  return *g && (egp.empty() || *eg) ? weights_create(*g, *eg, werr) : nullptr;
}

// each expert type's gate and down: ds1017's (IQ1_M, IQ2_XXS, IQ2_XS), UD-IQ1_M's (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S)
static const std::vector<const char*> kGsqExperts = {
    "blk.0.ffn_gate_exps.weight",  "blk.0.ffn_down_exps.weight",  "blk.10.ffn_gate_exps.weight",
    "blk.10.ffn_down_exps.weight", "blk.17.ffn_gate_exps.weight", "blk.17.ffn_down_exps.weight",
    "blk.23.ffn_down_exps.weight"};
static const std::vector<const char*> kUdExperts = {
    "blk.0.ffn_gate_exps.weight",  "blk.0.ffn_down_exps.weight",  "blk.20.ffn_gate_exps.weight",
    "blk.5.ffn_down_exps.weight",  "blk.38.ffn_gate_exps.weight", "blk.30.ffn_down_exps.weight",
    "blk.20.ffn_down_exps.weight"};
