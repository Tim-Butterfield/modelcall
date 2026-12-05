package shell

import (
	"errors"
	"fmt"
	"strings"

	"github.com/Tim-Butterfield/modelcall"
)

// devinSelect renders the devin-cli selector. An empty Model passes no model flag (the CLI's
// default). A Model with no space and no Effort is already a CLI slug, such as "gpt-5.4-medium" or
// "composer-2", and is passed verbatim. Otherwise the display name and effort are rendered with
// RenderDevinModel.
func devinSelect(c modelcall.Call) (string, error) {
	m := strings.TrimSpace(c.Model)
	if m == "" {
		if strings.TrimSpace(c.Effort) != "" {
			return "", errors.New("a Devin effort needs a model: name the display model it applies to")
		}
		return "", nil
	}
	if !strings.Contains(m, " ") && strings.TrimSpace(c.Effort) == "" {
		return m, nil
	}
	return RenderDevinModel(m, c.Effort)
}

// knownDevinBrands are the leading brand tokens accepted at the start of a Devin display model name
// being rendered, so an ambiguous partial name such as "Opus 4.8" is rejected rather than prefixed
// with "Claude". A verbatim slug is not checked.
var knownDevinBrands = map[string]bool{
	"claude": true, "gpt": true, "gemini": true, "deepseek": true,
	"glm": true, "kimi": true, "swe": true, "adaptive": true,
}

// RenderDevinModel converts a Devin display model name plus a separate effort level into the `--model`
// slug the Devin CLI expects: lowercase, spaces and periods replaced with hyphens, repeated hyphens
// collapsed, with the normalized effort appended. The devin-cli recipe renders a call's selector with
// it whenever the model contains a space or an effort is set (a space-free model with no effort is a
// slug, passed verbatim); it is exported so a caller can validate a configured name before any call.
// The display name must begin with a known brand token (Claude, GPT, Gemini, ...); a partial name such as
// "Opus 4.8" is rejected.
//
//	"Claude Opus 4.8" + "medium"          -> "claude-opus-4-8-medium"
//	"GPT-5.4"         + "Medium Thinking" -> "gpt-5-4-medium"
//	"Gemini 3.1 Pro"  + "High Thinking"   -> "gemini-3-1-pro-high"
//	"Opus 4.8"        + "medium"          -> error (ambiguous)
func RenderDevinModel(displayModel, effort string) (string, error) {
	name := strings.TrimSpace(displayModel)
	if name == "" {
		return "", errors.New("devin model is required (the full display model name from Devin IDE/Cascade, e.g. \"Claude Opus 4.8\")")
	}
	// Leading brand token (split on spaces/hyphens) must be recognized. A separator-only
	// value (e.g. "-" / "---") yields no fields → ambiguous, not a panic.
	fields := strings.FieldsFunc(name, func(r rune) bool { return r == ' ' || r == '-' })
	if len(fields) == 0 || !knownDevinBrands[strings.ToLower(fields[0])] {
		return "", fmt.Errorf("ambiguous Devin model %q; use the full display model name from Devin IDE/Cascade, such as \"Claude %s\"", displayModel, name)
	}

	slug := slugifyDevin(name)
	eff, err := normalizeDevinEffort(effort)
	if err != nil {
		return "", err
	}
	if eff != "" {
		slug += "-" + eff
	}
	return slug, nil
}

// slugifyDevin lowercases and replaces spaces + periods with hyphens, collapsing and
// trimming hyphens. No spaces or periods can survive.
func slugifyDevin(s string) string {
	s = strings.ToLower(s)
	s = strings.NewReplacer(" ", "-", ".", "-").Replace(s)
	for strings.Contains(s, "--") {
		s = strings.ReplaceAll(s, "--", "-")
	}
	return strings.Trim(s, "-")
}

// normalizeDevinEffort lowercases the effort, strips one trailing whole-word "thinking", and
// accepts only low/medium/high, or an effort that was empty to begin with. Anything else, including
// a bare "thinking", is an error.
func normalizeDevinEffort(effort string) (string, error) {
	e := strings.Join(strings.Fields(strings.ToLower(effort)), " ")
	if e == "" {
		return "", nil
	}
	e = strings.TrimSuffix(e, " thinking")
	switch e {
	case "low", "medium", "high":
		return e, nil
	default:
		return "", fmt.Errorf("unsupported Devin effort %q; use low, medium, or high", effort)
	}
}
