// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/prefill_audit.h"
#include "loomc/interop.h"
#include "loomc/result.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
namespace hrx::loom_port {
namespace {
using Constant = std::optional<int64_t>;
using Bindings = std::map<loom_value_id_t, Constant>;
struct Mapping {
  std::string category;
  size_t workloads;
  int rows, k, n;
  bool argument_dimensions = false;
  int active = -1;
};
bool Starts(const std::string &s, const std::string &prefix) {
  return s.compare(0, prefix.size(), prefix) == 0;
}
bool Ends(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
std::optional<Mapping> Classify(const std::string &name,
                                size_t workload_count) {
  // These are source ABIs, not universal positions inferred from name shape.
  // projection/ggml_*.loom: (tokens, input_size, output_size).
  for (const char *codec :
       {"q1_0", "q3k", "q8_0", "q4_0", "q4_1", "q4k", "q5k", "iq4_xs", "q6k",
        "q5_0", "iq4_nl", "iq3_s", "iq2_s", "q5_1", "lowbit256"}) {
    const std::string stem = std::string("ggml_linear_") + codec + "_q8_1_x4";
    if (name == stem ||
        ((std::string(codec) == "q4k" || std::string(codec) == "q6k") &&
         name == stem + "_compat"))
      return Mapping{
          "packed_linear", 3, 0, 1, 2, false, Ends(name, "_compat") ? 4 : -1};
  }
  if (name == "llm.projection.q4k_compat_swiglu")
    return Mapping{"packed_linear", 3, 0, 1, 2, false, 4};
  if (name == "llm.projection.q4k_q8_pair" ||
      name == "llm.projection.q4k_q8_quad" ||
      name == "llm.projection.q5k_q8_quad" ||
      name == "llm.projection.q6k_q8_quad")
    return Mapping{"packed_pair_quad", 3, 0, 1, 2};
  if (name == "llm.projection.q1_0_cohort")
    return Mapping{"packed_cohort", 4, 1, 2, 3};
  // f32_rows.loom launch(K,N,fixed_count,count_origin,count,input,weight,out).
  if (name == "llm.projection.f32_rows_kernel" ||
      name == "llm.projection.f16_rows_kernel" ||
      name == "llm.projection.bf16_rows_kernel")
    return Mapping{"unquantized_rows", 1, 0, 0, 1, true, 2};
  // Fixed wave size, followed by the small-prefix minimum/control workload.
  if (name == "llm.experts.indexed_swiglu_w2_small" ||
      name == "llm.experts.indexed_swiglu_w3_small" ||
      name == "llm.experts.indexed_swiglu_w4_small")
    return Mapping{"indexed_expert", 9, 3, 4, 2};
  if (name == "llm.experts.indexed_gate_w2_small" ||
      name == "llm.experts.indexed_gate_w3_small" ||
      name == "llm.experts.indexed_gate_w4_small" ||
      name == "llm.experts.indexed_down_w1_small" ||
      name == "llm.experts.indexed_down_w2_small" ||
      name == "llm.experts.indexed_down_w3_small")
    return Mapping{"indexed_expert", 8, 2, 3, 1};
  // Accept prior exports and the selector and singleton workloads.
  if (name == "llm.experts.bf16_project") {
    const size_t signature =
        workload_count >= 5 && workload_count <= 8 ? workload_count : 5;
    return Mapping{"bf16_expert", signature, 0, -1, -1};
  }
  if (name == "llm.decoder.attention_rows_h128" ||
      name == "llm.decoder.attention_rows_h64" ||
      Starts(name, "llm.attention.window_rows_h128_") ||
      name == "llm.attention.gated_window_rows_h128" ||
      name == "llm.attention.gated_window_rows_h256" ||
      name == "llm.attention.decision_rows_h128")
    return Mapping{"scalar_attention", 3, 0, -1, -1};
  if (name == "llama32_attention_rows" || name == "gemma3_attention_rows")
    return Mapping{"scalar_attention", 1, 0, -1, -1};
  if (name == "llm.attention.attend_h256_scaled_rows" ||
      name == "llm.attention.attend_h256_scaled_small" ||
      name == "llm.attention.attend_padded_h256" ||
      name == "llm.attention.attend_padded_h512" ||
      name == "llm.attention.attend_padded_h256_small" ||
      name == "llm.attention.attend_padded_h512_small" ||
      name == "llm.attention.attend_sink_h64" ||
      name == "llm.attention.attend_sink_h128" ||
      name == "llm.platform.attention.h128_gqa2_rows" ||
      name == "llm.platform.attention.h128_gqa2_rows_pair")
    return Mapping{"scalar_attention", 2, 0, -1, -1};
  return std::nullopt;
}
// Fixed integers carry raw low bits. Keep signed payloads canonical for
// comparisons; i1 remains the boolean0/1 domain at address boundaries.
int IntegerBits(loom_scalar_type_t type) {
  switch (type) {
  case LOOM_SCALAR_TYPE_I1:
    return 1;
  case LOOM_SCALAR_TYPE_I8:
    return 8;
  case LOOM_SCALAR_TYPE_I16:
    return 16;
  case LOOM_SCALAR_TYPE_I32:
    return 32;
  case LOOM_SCALAR_TYPE_I64:
    return 64;
  default:
    return 0;
  }
}
int64_t NarrowInteger(int64_t value, int bits) {
  if (bits == 64)
    return value;
  const uint64_t modulus = uint64_t{1} << bits;
  const uint64_t low = uint64_t(value) & (modulus - 1);
  if (bits == 1 || low < modulus / 2)
    return int64_t(low);
  return int64_t(low) - int64_t(modulus);
}
class Audit {
public:
  Audit(const loom_module_t *module, const PrefillAuditPolicy &policy,
        PrefillAuditReport *report)
      : module_(module), policy_(policy), report_(report) {
    for (uint32_t i = 0; i < module_->symbols.count; ++i) {
      const auto &symbol = module_->symbols.entries[i];
      const auto text =
          loom_string_table_get(&module_->strings, symbol.name_id);
      names_[i] = std::string(text.data, text.size);
      if (symbol.defining_op)
        definitions_[names_[i]] = symbol.defining_op;
    }
  }
  void Run(const std::vector<PrefillAuditRoot> &roots) {
    report_->roots = roots;
    if (roots.empty()) {
      for (const auto &[name, op] : definitions_) {
        if (loom_command_def_isa(op) &&
            loom_command_def_visibility(op) == LOOM_COMMAND_VISIBILITY_PUBLIC)
          report_->roots.push_back({name, std::nullopt});
      }
    }
    if (report_->roots.empty()) {
      Add("unresolved", {}, {}, "no_public_roots");
      return;
    }
    for (auto &root : report_->roots) {
      root_ = &root;
      const auto start_visits = report_->visits;
      const auto start_unresolved = report_->unresolved_count;
      root.capacity_source =
          root.logical_rows ? "explicit_descriptor" : "unknown";
      inferred_.clear();
      pending_.clear();
      visited_.clear();
      stack_.clear();
      Call(root.symbol, {}, {}, false, true);
      if (!root.logical_rows && inferred_.size() == 1) {
        root.logical_rows = *inferred_.begin();
        root.capacity_source = "ordinary_ir_abi";
      }
      for (const auto &pending : pending_)
        ClassifiedKernel(pending);
      if (!root.logical_rows || *root.logical_rows <= 0)
        Add("unresolved", root.symbol, {}, "uninspected_root_capacity");
      root.visits = report_->visits - start_visits;
      root.inspection = !root.visits ? "uninspected"
                        : (report_->unresolved_count != start_unresolved ||
                           report_->visits >= policy_.max_visits)
                            ? "incomplete"
                            : "inspected";
      for (auto *records :
           {&report_->findings, &report_->exemptions, &report_->unresolved})
        for (auto &record : *records)
          if (record.root == root.symbol)
            record.root_capacity = root.logical_rows;
    }
  }

private:
  std::string Name(loom_symbol_ref_t symbol) const {
    auto it = names_.find(symbol.symbol_id);
    return it == names_.end() ? "<missing-symbol>" : it->second;
  }
  void Add(const std::string &kind, const std::string &path,
           const std::string &callee, const std::string &reason,
           const std::string &category = {}, Constant rows = {},
           Constant k = {}, Constant n = {}, Constant active = {},
           bool dynamic = false) {
    size_t *count = &report_->unresolved_count;
    auto *records = &report_->unresolved;
    if (kind == "finding") {
      count = &report_->finding_count;
      records = &report_->findings;
    }
    if (kind == "exemption") {
      count = &report_->exemption_count;
      records = &report_->exemptions;
    }
    ++*count;
    if (report_->findings.size() + report_->exemptions.size() +
            report_->unresolved.size() >=
        policy_.max_records) {
      report_->records_truncated = true;
      return;
    }
    records->push_back({root_ ? root_->symbol : "", path, callee, category,
                        reason, root_ ? root_->logical_rows : Constant{}, rows,
                        active, k, n, dynamic});
  }
  Constant Value(loom_value_id_t value, const Bindings &env, int depth = 0) {
    if (depth > 128)
      return {};
    auto it = env.find(value);
    if (it != env.end())
      return it->second;
    auto *op = loom_value_def_op(loom_module_value(module_, value));
    if (!op)
      return {};
    if (loom_index_constant_isa(op))
      return loom_index_constant_value(op).i64;
    if (loom_scalar_constant_isa(op)) {
      auto type = loom_module_value_type(module_, value);
      // Only integer/boolean constants participate in audit geometry.
      if (loom_type_is_scalar(type) &&
          loom_scalar_type_is_integer(loom_type_element_type(type)))
        return NarrowInteger(loom_scalar_constant_value(op).i64,
                             IntegerBits(loom_type_element_type(type)));
      return {};
    }
    auto operands = loom_op_operands(op);
    auto val = [&](int i) { return Value(operands[i], env, depth + 1); };
    if (loom_index_cast_isa(op)) {
      const auto input = val(0);
      if (!input)
        return {};
      const auto source =
          loom_type_element_type(loom_module_value_type(module_, operands[0]));
      const auto target =
          loom_type_element_type(loom_module_value_type(module_, value));
      const int bits = IntegerBits(target);
      if (bits)
        return NarrowInteger(*input, bits);
      int64_t converted = *input;
      if (target == LOOM_SCALAR_TYPE_OFFSET) {
        const int source_bits = IntegerBits(source);
        if (source_bits && source_bits < 64)
          converted =
              int64_t(uint64_t(*input) & ((uint64_t{1} << source_bits) - 1));
        // Offset carriers are target-selected. Prove representability for
        // both32- and64-bit carriers; otherwise retain an unknown constant.
        if (converted >= 0 && uint64_t(converted) <= UINT32_MAX)
          return converted;
      } else if (target == LOOM_SCALAR_TYPE_INDEX && converted >= INT32_MIN &&
                 converted <= INT32_MAX) {
        return converted;
      }
      return {};
    }
    if (loom_index_assume_isa(op) || loom_index_constexpr_isa(op))
      return val(0);
    if (loom_scf_select_isa(op)) {
      auto c = val(0), a = val(1), b = val(2);
      return c ? (*c ? a : b) : (a == b ? a : Constant{});
    }
    if (op->operand_count == 2) {
      auto a = val(0), b = val(1);
      if (!a || !b)
        return {};
      if (loom_index_add_isa(op)) {
        int64_t v;
        if (!__builtin_add_overflow(*a, *b, &v))
          return v;
      }
      if (loom_index_sub_isa(op)) {
        int64_t v;
        if (!__builtin_sub_overflow(*a, *b, &v))
          return v;
      }
      if (loom_index_mul_isa(op)) {
        int64_t v;
        if (!__builtin_mul_overflow(*a, *b, &v))
          return v;
      }
      if (loom_scalar_andi_isa(op))
        return *a & *b;
      if (loom_scalar_ori_isa(op))
        return *a | *b;
      if (loom_index_cmp_isa(op) || loom_scalar_cmpi_isa(op)) {
        int pred = loom_index_cmp_isa(op) ? int(loom_index_cmp_predicate(op))
                                          : int(loom_scalar_cmpi_predicate(op));
        switch (pred) {
        case 0:
          return *a == *b;
        case 1:
          return *a != *b;
        case 2:
          return *a < *b;
        case 3:
          return *a <= *b;
        case 4:
          return *a > *b;
        case 5:
          return *a >= *b;
        case 6:
          return uint64_t(*a) < uint64_t(*b);
        case 7:
          return uint64_t(*a) <= uint64_t(*b);
        case 8:
          return uint64_t(*a) > uint64_t(*b);
        case 9:
          return uint64_t(*a) >= uint64_t(*b);
        }
      }
    }
    return {};
  }
  template <class Span>
  std::vector<Constant> Values(Span span, const Bindings &env) {
    std::vector<Constant> values;
    for (size_t i = 0; i < span.count; ++i)
      values.push_back(Value(span.values[i], env));
    return values;
  }
  void Kernel(const loom_op_t *op, const Bindings &env, const std::string &path,
              bool dynamic) {
    auto name = Name(loom_kernel_launch_callee(op));
    const auto workloads = loom_kernel_launch_workloads(op);
    auto mapping = Classify(name, workloads.count);
    // Materialization inlines ordinary execute wrappers. This exact embedding
    // ABI retains logical C, before downstream projection rounding to P.
    if (name == "llm.embedding.ordinary_f32_kernel") {
      auto w = Values(workloads, env);
      auto a = loom_kernel_launch_arguments(op);
      if (w.size() == 1 && a.count == 9 && w[0] && *w[0] > 0 &&
          definitions_.count(name))
        inferred_.insert(*w[0]);
    }
    if (!mapping) {
      ++report_->unclassified_launches;
      if (!definitions_.count(name))
        Add("unresolved", path, name, "missing_kernel_definition", {}, {}, {},
            {}, {}, dynamic);
      return;
    }
    pending_.push_back({name, path, *mapping, Values(workloads, env),
                        Values(loom_kernel_launch_arguments(op), env),
                        dynamic});
  }
  struct Pending {
    std::string name, path;
    Mapping mapping;
    std::vector<Constant> workloads, arguments;
    bool dynamic;
  };
  void ClassifiedKernel(const Pending &pending) {
    const auto &[name, path, m, w, a, dynamic] = pending;
    if (w.size() != m.workloads || (m.argument_dimensions && a.size() != 8)) {
      Add("unresolved", path, name, "malformed_classifier_abi", m.category, {},
          {}, {}, {}, dynamic);
      return;
    }
    auto dimension = [](const std::vector<Constant> &v, int i) -> Constant {
      return i >= 0 && size_t(i) < v.size() ? v[i] : Constant{};
    };
    Constant rows = dimension(w, m.rows),
             k = dimension(m.argument_dimensions ? a : w, m.k),
             n = dimension(m.argument_dimensions ? a : w, m.n);
    Constant active = dimension(a, m.active);
    if (active && *active < 0)
      active.reset(); // negative fixed_count selects a device buffer load.
    if (m.category == "bf16_expert") {
      if (w[3]) {
        k = *w[3] ? 2560 : 640;
        n = *w[3] ? 640 : 2560;
      }
    }
    std::string kind = "finding", reason = "potential_multirow_fallback";
    if (!definitions_.count(name)) {
      kind = "unresolved";
      reason = "missing_kernel_definition";
    } else if (root_->logical_rows && *root_->logical_rows > 0 &&
               *root_->logical_rows < policy_.threshold) {
      kind = "exemption";
      reason = "outside_large_prefill_policy";
    } else if (!rows || *rows <= 0) {
      kind = "unresolved";
      reason = "unknown_launch_rows";
    } else if (*rows < policy_.threshold) {
      kind = "exemption";
      reason = "outside_large_prefill_policy";
    } else if (m.category != "scalar_attention" &&
               (!n || !k || *n <= 0 || *k <= 0)) {
      kind = "unresolved";
      reason = "unknown_projection_dimensions";
    } else if (m.category != "scalar_attention" && (*n < 64 || *n % 64 != 0)) {
      kind = "exemption";
      reason = "narrow_unaligned_width";
    }
    Add(kind, path, name, reason, m.category, rows, k, n, active, dynamic);
  }
  std::vector<Constant> Call(const std::string &name,
                             const std::vector<Constant> &args,
                             const std::string &path, bool dynamic,
                             bool root = false) {
    const std::string next = path.empty() ? name : path + " -> " + name;
    auto it = definitions_.find(name);
    if (it == definitions_.end()) {
      Add("unresolved", next, name, "missing_callee_definition");
      return {};
    }
    const auto *op = it->second;
    if (!loom_command_def_isa(op) && !loom_func_def_isa(op)) {
      Add("unresolved", next, name, "unsupported_callee_kind");
      return {};
    }
    auto *region = loom_command_def_isa(op) ? loom_command_def_body(op)
                                            : loom_func_def_body(op);
    if (!region || region->block_count != 1) {
      Add("unresolved", next, name, "unsupported_callee_blocks");
      return {};
    }
    auto *block = region->blocks[0];
    if (!root && args.size() != block->arg_count) {
      Add("unresolved", next, name, "malformed_call_arguments");
      return {};
    }
    if (stack_.count(name) || stack_.size() >= 128) {
      Add("unresolved", next, name, "recursive_call");
      return {};
    }
    std::string key = name + (dynamic ? "?" : "!");
    for (auto a : args)
      key += a ? ":" + std::to_string(*a) : ":?";
    auto seen = visited_.find(key);
    if (seen != visited_.end())
      return seen->second;
    bool ordinary_signature = block->arg_count == 8;
    if (ordinary_signature) {
      ordinary_signature =
          loom_type_is_scalar(loom_block_arg_type(module_, block, 0)) &&
          loom_type_element_type(loom_block_arg_type(module_, block, 0)) ==
              LOOM_SCALAR_TYPE_INDEX;
      for (size_t i = 1; i < 8; ++i)
        ordinary_signature &=
            loom_type_is_buffer(loom_block_arg_type(module_, block, i));
    }
    if (ordinary_signature && loom_command_def_isa(op) &&
        Starts(name, "loom_port.") && Ends(name, ".execute") &&
        loom_command_def_specialization_count(op) == 1 &&
        block->arg_count == 8 && !args.empty() && args[0])
      inferred_.insert(*args[0]);
    Bindings env;
    for (size_t i = 0; i < block->arg_count; ++i)
      env[block->arg_ids[i]] = i < args.size() ? args[i] : Constant{};
    stack_.insert(name);
    std::vector<Constant> returns;
    Region(region, env, next, dynamic, &returns);
    stack_.erase(name);
    visited_[key] = returns;
    return returns;
  }
  void Region(const loom_region_t *region, Bindings env,
              const std::string &path, bool dynamic,
              std::vector<Constant> *returns = nullptr) {
    if (!region)
      return;
    for (size_t b = 0; b < region->block_count; ++b) {
      for (auto *op = region->blocks[b]->first_op; op; op = op->next_op) {
        if (report_->visits >= policy_.max_visits) {
          if (!budget_reported_) {
            Add("unresolved", path, {}, "visit_budget_exceeded");
            budget_reported_ = true;
          }
          return;
        }
        ++report_->visits;
        if (loom_func_return_isa(op)) {
          if (returns && !dynamic)
            *returns = Values(loom_func_return_operands(op), env);
          return;
        }
        if (loom_kernel_launch_isa(op)) {
          Kernel(op, env, path, dynamic);
          continue;
        }
        if (loom_command_launch_isa(op)) {
          auto values = Values(loom_command_launch_specializations(op), env);
          auto bindings = Values(loom_command_launch_bindings(op), env);
          values.insert(values.end(), bindings.begin(), bindings.end());
          Call(Name(loom_command_launch_callee(op)), values, path, dynamic);
          continue;
        }
        if (loom_func_call_isa(op)) {
          auto values =
              Call(Name(loom_func_call_callee(op)),
                   Values(loom_func_call_operands(op), env), path, dynamic);
          for (size_t i = 0; i < op->result_count; ++i)
            env[loom_op_results(op)[i]] =
                i < values.size() ? values[i] : Constant{};
          continue;
        }
        if (loom_scf_if_isa(op)) {
          auto condition = Value(loom_scf_if_condition(op), env);
          auto *yes = loom_scf_if_then_region(op);
          auto *no = loom_scf_if_else_region(op);
          if (!condition || *condition)
            Region(yes, env, path, dynamic || !condition, returns);
          if (!condition || !*condition)
            Region(no, env, path, dynamic || !condition, returns);
          // Constant selected yields are available to subsequent dispatches.
          if (condition) {
            auto *chosen = *condition ? yes : no;
            if (chosen && chosen->block_count == 1) {
              auto *term = chosen->blocks[0]->last_op;
              if (term && loom_scf_yield_isa(term)) {
                auto values = Values(loom_scf_yield_values(term), env);
                for (size_t i = 0; i < values.size() && i < op->result_count;
                     ++i)
                  env[loom_op_results(op)[i]] = values[i];
              }
            }
          }
          continue;
        }
        if (loom_scf_for_isa(op)) {
          auto low = Value(loom_scf_for_lower_bound(op), env),
               high = Value(loom_scf_for_upper_bound(op), env),
               step = Value(loom_scf_for_step(op), env);
          if (low && high && step && *step > 0 && *low >= *high)
            continue;
          // Loop-carried values/induction are unknown; never assume iteration0.
          Region(loom_scf_for_body(op), env, path, true);
          continue;
        }
        for (size_t r = 0; r < op->region_count; ++r)
          Region(loom_op_regions(op)[r], env, path,
                 dynamic || op->region_count > 1);
      }
    }
  }
  const loom_module_t *module_;
  const PrefillAuditPolicy &policy_;
  PrefillAuditReport *report_;
  PrefillAuditRoot *root_ = nullptr;
  std::map<loom_symbol_id_t, std::string> names_;
  std::map<std::string, const loom_op_t *> definitions_;
  std::map<std::string, std::vector<Constant>> visited_;
  std::set<std::string> stack_;
  std::set<int64_t> inferred_;
  std::vector<Pending> pending_;
  bool budget_reported_ = false;
};
std::string Quote(const std::string &s) {
  std::string out = "\"";
  const char *hex = "0123456789abcdef";
  // JSON uses Unicode escapes, not escaped UTF8 bytes (which change identity).
  const auto escape = [&](uint32_t code, std::string *target) {
    target->append("\\u");
    for (int shift = 12; shift >= 0; shift -= 4)
      *target += hex[(code >> shift) & 15];
  };
  for (size_t i = 0; i < s.size();) {
    uint32_t code = static_cast<unsigned char>(s[i++]);
    if (code >= 128) {
      int extra = code < 224 ? 1 : code < 240 ? 2 : 3;
      code &= (1u << (6 - extra)) - 1;
      bool valid = i + extra <= s.size();
      for (int j = 0; valid && j < extra; ++j) {
        auto next = static_cast<unsigned char>(s[i++]);
        valid = (next & 192) == 128;
        code = (code << 6) | (next & 63);
      }
      if (!valid || code > 0x10ffff)
        code = 0xfffd;
    }
    if (code == '"' || code == '\\') {
      out += '\\';
      out += char(code);
    } else if (code < 32 || code >= 127) {
      if (code > 0xffff) {
        code -= 0x10000;
        escape(0xd800 + (code >> 10), &out);
        escape(0xdc00 + (code & 1023), &out);
      } else
        escape(code, &out);
    } else
      out += char(code);
  }
  return out + "\"";
}
std::string Number(Constant v) { return v ? std::to_string(*v) : "null"; }
} // namespace
std::string PrefillAuditReport::verdict() const {
  return finding_count      ? "fallback_detected"
         : unresolved_count ? "incomplete"
                            : "pass";
}
bool AuditPrefill(const loomc_module_t *module,
                  const std::vector<PrefillAuditRoot> &roots,
                  const PrefillAuditPolicy &policy, PrefillAuditReport *report,
                  std::string *error) {
  if (!error)
    return false;
  if (!module || !report) {
    *error = "prefill audit requires module and report";
    return false;
  }
  *report = {};
  error->clear();
  if (policy.threshold < 1 || !policy.max_visits || !policy.max_records) {
    *error = "invalid prefill audit policy";
    return false;
  }
  loomc_module_interop_view_t view{};
  loomc_result_t *result = nullptr;
  // The read-only projection may populate verification caches, but does not
  // rewrite IR. The caller retains exclusive ownership during this check.
  auto status =
      loomc_module_get_interop_view(const_cast<loomc_module_t *>(module),
                                    loomc_allocator_system(), &view, &result);
  const bool ok = loomc_status_is_ok(status);
  if (!ok) {
    auto text = loomc_status_message(status);
    error->assign(text.data, text.size);
  }
  loomc_status_free(status);
  std::unique_ptr<loomc_result_t, decltype(&loomc_result_release)> owner(
      result, loomc_result_release);
  if (!ok || !result || !loomc_result_succeeded(result) || !view.module) {
    if (error->empty())
      *error = "prefill audit interop unavailable";
    for (size_t i = 0; result && i < loomc_result_diagnostic_count(result);
         ++i) {
      auto *d = loomc_result_diagnostic_at(result, i);
      error->append("; ").append(d->message.data, d->message.size);
    }
    return false;
  }
  report->threshold = policy.threshold;
  Audit(view.module, policy, report).Run(roots);
  return true;
}
std::string PrefillAuditJson(const PrefillAuditReport &r) {
  std::string out =
      "{\"version\":1,\"policy\":\"classified_fallback_v1\",\"threshold\":" +
      std::to_string(r.threshold) +
      ",\"evidence\":\"static_potential_routes\",\"verdict\":" +
      Quote(r.verdict()) + ",\"visits\":" + std::to_string(r.visits) +
      ",\"unclassified_launches\":" + std::to_string(r.unclassified_launches) +
      ",\"coverage\":\"classified_classes_only\",\"finding_count\":" +
      std::to_string(r.finding_count) +
      ",\"exemption_count\":" + std::to_string(r.exemption_count) +
      ",\"unresolved_count\":" + std::to_string(r.unresolved_count);
  bool truncated = r.records_truncated;
  out += ",\"roots\":[";
  size_t count = 0;
  for (const auto &root : r.roots) {
    auto entry = "{\"symbol\":" + Quote(root.symbol) +
                 ",\"root_capacity\":" + Number(root.logical_rows) +
                 ",\"inspection\":" + Quote(root.inspection) +
                 ",\"visits\":" + std::to_string(root.visits) +
                 ",\"capacity_source\":" + Quote(root.capacity_source) + "}";
    if (out.size() + entry.size() > 4096) {
      truncated = true;
      break;
    }
    if (count++)
      out += ',';
    out += entry;
  }
  out += "],\"root_count\":" + std::to_string(r.roots.size());
  for (const auto &[name, records] : std::vector<
           std::pair<std::string, const std::vector<PrefillAuditRecord> *>>{
           {"findings", &r.findings},
           {"exemptions", &r.exemptions},
           {"unresolved", &r.unresolved}}) {
    out += "," + Quote(name) + ":[";
    count = 0;
    for (const auto &v : *records) {
      std::string entry =
          "{\"root\":" + Quote(v.root) + ",\"path\":" + Quote(v.path) +
          ",\"callee\":" + Quote(v.callee) +
          ",\"operation_class\":" + Quote(v.operation_class) +
          ",\"classification\":" + Quote(v.classification) +
          ",\"root_capacity\":" + Number(v.root_capacity) +
          ",\"launch_rows\":" + Number(v.launch_rows) +
          ",\"runtime_active_rows\":" + Number(v.runtime_active_rows) +
          ",\"K\":" + Number(v.k) + ",\"N\":" + Number(v.n) +
          ",\"dynamic_branch\":" + (v.dynamic_branch ? "true" : "false") + "}";
      if (out.size() + entry.size() > 24000) {
        truncated = true;
        break;
      }
      if (count++)
        out += ',';
      out += entry;
    }
    out += ']';
  }
  return out + ",\"records_truncated\":" + (truncated ? "true" : "false") + "}";
}
} // namespace hrx::loom_port
