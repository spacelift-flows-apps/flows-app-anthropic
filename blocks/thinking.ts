import Anthropic from "@anthropic-ai/sdk";

export type Effort = "low" | "medium" | "high" | "xhigh" | "max";

function matchesAny(model: string, ids: string[]): boolean {
  const normalized = model.toLowerCase();
  return ids.some((id) => normalized.includes(id));
}

// For 5.x IDs, which prefix newer ones (`claude-opus-5` in `claude-opus-5-5`); they
// only get a platform prefix like `global.anthropic.`, never a suffix.
function matchesExactly(model: string, ids: string[]): boolean {
  const normalized = model.toLowerCase();
  return ids.some((id) => normalized.endsWith(id));
}

// Older models that use a fixed thinking budget instead of newer "adaptive" thinking.
// Anything not listed - including future models - is treated as adaptive, since it's
// easier to track the shrinking set of old models than to predict new ones.
// Opus 4 and Sonnet 4 need their dated IDs listed explicitly: the `-4-0` alias segment
// is not a substring of the dated `-4-20250514` form, so the alias alone would miss it.
const LEGACY_THINKING_MODELS = [
  "claude-3",
  "claude-opus-4-0",
  "claude-opus-4-20250514",
  "claude-opus-4-1",
  "claude-opus-4-5",
  "claude-sonnet-4-0",
  "claude-sonnet-4-20250514",
  "claude-sonnet-4-5",
  "claude-haiku-4-5",
];

// Adaptive models that turn thinking off with `{ type: "disabled" }`. Sonnet 5.5 uses
// `between_tools` instead; Opus 5.5, Fable, Mythos and unknown models can't turn it off.
const DISABLED_THINKING_FAMILIES = ["claude-opus-4", "claude-sonnet-4"];
const DISABLED_THINKING_MODELS = [
  "claude-opus-5",
  "claude-sonnet-5",
  "claude-haiku-5-5",
];

// Models that accept a forced `tool_choice` (`any` or a named tool): every Claude 3 and 4
// model, then exact 5.x IDs. Newer ones reject it with a 400; unknown ones are treated as newer.
const FORCED_TOOL_CHOICE_FAMILIES = [
  "claude-3",
  "claude-opus-4",
  "claude-sonnet-4",
  "claude-haiku-4",
];
const FORCED_TOOL_CHOICE_MODELS = [
  "claude-opus-5",
  "claude-sonnet-5",
  "claude-haiku-5-5",
  "claude-fable-5",
  "claude-mythos-5",
];

// Models that still accept a non-default `temperature`; newer ones reject it with a 400.
// Opus 4 / Sonnet 4 dated IDs listed explicitly.
const TEMPERATURE_MODELS = [
  "claude-3",
  "claude-opus-4-0",
  "claude-opus-4-20250514",
  "claude-opus-4-1",
  "claude-opus-4-5",
  "claude-opus-4-6",
  "claude-sonnet-4-0",
  "claude-sonnet-4-20250514",
  "claude-sonnet-4-5",
  "claude-sonnet-4-6",
  "claude-haiku-4-5",
];

export function usesAdaptiveThinking(model: string): boolean {
  return !matchesAny(model, LEGACY_THINKING_MODELS);
}

export function supportsTemperature(model: string): boolean {
  return matchesAny(model, TEMPERATURE_MODELS);
}

export function supportsForcedToolChoice(model: string): boolean {
  return (
    matchesAny(model, FORCED_TOOL_CHOICE_FAMILIES) ||
    matchesExactly(model, FORCED_TOOL_CHOICE_MODELS)
  );
}

// Adaptive models that predate the `xhigh` effort level (it arrived with Opus 4.7 /
// Sonnet 5). They accept `effort` - including `max` - but reject `xhigh` with a 400.
const NO_XHIGH_EFFORT_MODELS = ["claude-opus-4-6", "claude-sonnet-4-6"];

export function rejectsXhighEffort(model: string) {
  return matchesAny(model, NO_XHIGH_EFFORT_MODELS);
}

// Adaptive models use `{ type: "adaptive" }` (depth via `output_config.effort`);
// older models keep the fixed `budget_tokens`.
export function buildThinkingConfig(
  model: string,
  thinking: boolean | undefined,
  thinkingBudget: number | undefined,
): Anthropic.Beta.Messages.BetaThinkingConfigParam | undefined {
  if (usesAdaptiveThinking(model)) {
    if (thinking) {
      return { type: "adaptive" };
    }
    if (matchesAny(model, ["claude-sonnet-5-5"])) {
      return { type: "between_tools" };
    }
    // Adaptive models think by default, so they need an explicit disable; the ones
    // that reject it get no `thinking` field and low effort instead.
    return matchesAny(model, DISABLED_THINKING_FAMILIES) ||
      matchesExactly(model, DISABLED_THINKING_MODELS)
      ? { type: "disabled" }
      : undefined;
  }

  return thinking && thinkingBudget
    ? { type: "enabled", budget_tokens: thinkingBudget }
    : undefined;
}

// Effort sets adaptive thinking's depth. With thinking off, models that can't turn it off get
// `low`; the rest keep their default (`disabled` rejects `xhigh`/`max`, Haiku 4.5 any effort).
export function effortForModel(
  model: string,
  effort: Effort | undefined,
  thinkingConfig: Anthropic.Beta.Messages.BetaThinkingConfigParam | undefined,
): Effort | undefined {
  if (thinkingConfig?.type === "adaptive") {
    return effort;
  }

  return thinkingConfig === undefined && usesAdaptiveThinking(model)
    ? "low"
    : undefined;
}

// Temperature is rejected while thinking is on (enabled or adaptive), and newest
// models reject it entirely - send it only when the model allows it AND thinking is off.
export function temperatureForModel(
  model: string,
  temperature: number | undefined,
  thinkingConfig: Anthropic.Beta.Messages.BetaThinkingConfigParam | undefined,
): number | undefined {
  if (!supportsTemperature(model)) {
    return undefined;
  }

  const thinkingOn =
    thinkingConfig?.type === "enabled" || thinkingConfig?.type === "adaptive";
  return thinkingOn ? undefined : temperature;
}
