// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/expr_lowering_internal.h"

#include <tuple>

namespace hrx::jinja::internal {

Value Lowering::Get(Value subject, ValueId key, bool used) {
  if (used)
    UseExternal(subject);
  const auto data = Data(subject);
  const auto identity = std::make_tuple(data, subject.kind, key);
  const auto found = nested_lookups_.find(identity);
  if (found != nested_lookups_.end())
    return TupleResult(found->second, subject);
  if (frame_.macro && data == frame_.environment.data &&
      subject.kind == frame_.environment.kind && !dormant_branch_) {
    // The entrypoint already validated this environment. Materialize one
    // table only in macros that read it, and keep the existing macro ABI.
    auto &environment = frame_.environment;
    if (environment.parsed_members.empty()) {
      ScopedValue prologue(body_, &function_->Body());
      const auto table = ReadMembers(data);
      environment.parsed_members = table.records;
      environment.parsed_count = table.count;
    }
    subject.parsed_members = environment.parsed_members;
    subject.parsed_count = environment.parsed_count;
  }
  Value result;
  if (!subject.parsed_members.empty()) {
    result = Pair("jinja.get_members",
                  {data, subject.parsed_members, subject.parsed_count, key},
                  {"buffer", "buffer", "i64", "buffer"});
  } else {
    const auto table = MappingMembers(subject, data);
    result = Pair(
        "jinja.get_cached",
        {data, subject.kind, table.is_mapping, table.records, table.count, key},
        {"buffer", "i64", "i1", "buffer", "i64", "buffer"});
  }
  nested_lookups_.emplace(identity, result);
  return TupleResult(result, subject);
}

MemberTable Lowering::ReadMembers(ValueId data) {
  const MemberTable table{Fresh(), Fresh(), {}};
  const auto type = Fresh();
  module_.Declare({"members"},
                  {{"buffer"}, {"buffer", "i32", "i64"}, {"value"}, "json"});
  Line(table.records + ", " + type + ", " + table.count + " = func.call " +
       SymbolRef{"members"} + "(" + data +
       ") : (buffer) -> (buffer, i32, i64)");
  return table;
}

MemberTable Lowering::MappingMembers(const Value &subject, ValueId data) {
  if (!subject.parsed_members.empty())
    return {subject.parsed_members, subject.parsed_count, Bool(true)};
  const auto key = std::make_pair(data, subject.kind);
  if (const auto found = member_tables_.find(key);
      found != member_tables_.end())
    return found->second;
  const auto is_mapping = Compare("eq", subject.kind, Tag(ValueTag::Mapping));
  MemberTable table;
  if (const auto known = ConstantBool(is_mapping)) {
    table = *known ? ReadMembers(data) : MemberTable{Literal(""), I64(0), {}};
    table.is_mapping = is_mapping;
  } else {
    table = {Fresh(), Fresh(), is_mapping};
    SelectOperands(
        is_mapping, {{table.records, "buffer"}, {table.count, "i64"}},
        [&] {
          const auto parsed = ReadMembers(data);
          EmitYield({parsed.records, parsed.count}, {"buffer", "i64"});
        },
        [&] { EmitYield({Literal(""), I64(0)}, {"buffer", "i64"}); });
  }
  member_tables_.emplace(key, table);
  return table;
}

ValueId Lowering::Contains(Value container, Value item) {
  const auto data = Data(container);
  const auto key = Data(item);
  const auto restricted = container.tuple_data || item.tuple_data;
  const auto mapping_path = [&](const MemberTable &table) {
    return Call("jinja.contains_members",
                {data, table.records, table.count, key, item.kind},
                {"buffer", "buffer", "i64", "buffer", "i64"}, "i1");
  };
  if (container.known == KnownKind::Mapping)
    return mapping_path(MappingMembers(container, data));
  const auto fallback = [&] {
    if (restricted)
      return Call("jinja.contains_with_policy",
                  {data, container.kind, key, item.kind, Bool(false)},
                  {"buffer", "i64", "buffer", "i64", "i1"}, "i1");
    return Call("jinja.contains", {data, container.kind, key, item.kind},
                {"buffer", "i64", "buffer", "i64"}, "i1");
  };
  if (container.known != KnownKind::Unknown ||
      (item.known != KnownKind::String &&
       !member_tables_.count({data, container.kind})))
    return fallback();
  const auto table = MappingMembers(container, data);
  const auto present = Fresh();
  SelectOperands(
      table.is_mapping, {{present, "i1"}},
      [&] { EmitYield({mapping_path(table)}, {"i1"}); },
      [&] { EmitYield({fallback()}, {"i1"}); });
  return present;
}

Value Lowering::TupleResult(Value result, const Value &source) {
  result.tuple_data = source.tuple_data;
  return result;
}

Value Lowering::NamespaceField(const std::string &name,
                               const std::string &field, State &state) {
  const auto id = state.bindings.at(name);
  auto &object = state.namespaces.at(id);
  const auto found = object.fields.find(field);
  const auto value = found == object.fields.end() ? Undefined() : found->second;
  if (object.known_present == 1)
    return value;
  const auto fallback = state.locals.at(name);
  if (object.known_present == 0)
    return Get(fallback, Literal(field), object.may_read_external_fallback);
  return SelectValue(
      object.present, state, [&](State &) { return value; },
      [&](State &) {
        return Get(fallback, Literal(field), object.may_read_external_fallback);
      });
}

Value Lowering::Name(const std::string &name, State &state, size_t offset,
                     bool used) {
  if (name == "range") {
    Fail(offset, "range values are supported only as immediate loop iterables");
    return Undefined();
  }
  if (name == "loop" && !frame_.loops.empty() && frame_.loops.back().filtered) {
    Fail(offset, "filtered-loop metadata is not supported");
    return Undefined();
  }
  if (macros_.count(name)) {
    Fail(offset, "macro objects cannot escape as values");
    return Undefined();
  }
  if (state.bindings.count(name)) {
    Fail(
        offset,
        "namespace objects support field access and defined tests, not JSON values");
    return Undefined();
  }
  const auto found = state.locals.find(name);
  if (found != state.locals.end()) {
    if (used)
      UseExternal(found->second);
    return found->second;
  }
  if (name == "raise_exception")
    return {Literal(""), Tag(ValueTag::Callable), KnownKind::Callable};
  if (name == "strftime_now") {
    RecordProtected("__loom_port_strftime_now");
    const auto capability =
        Get(frame_.environment, Literal("__loom_port_strftime_now"));
    const auto present = Compare("eq", capability.kind, Tag(ValueTag::Mapping));
    const auto callable = Tag(ValueTag::Callable),
               absent = Tag(ValueTag::Undefined), kind = Fresh();
    Line(kind + " = scf.select " + present + ", " + callable + ", " + absent +
         " : i64");
    return {Data(capability), kind};
  }
  return External(name, used, offset);
}

} // namespace hrx::jinja::internal
