package config

import (
	"os"
	"reflect"
	"regexp"
	"testing"
)

// TestConfigYAMLDocumentsEveryOption pins the committed config.yaml to the Config
// struct: every configurable field must appear as a key in config.yaml so the
// example stays a complete reference. It walks the struct by reflection, so a new
// field added without documenting it here fails the build. Goals are excluded —
// they live in goals.yaml, not config.yaml. A commented-out optional key (e.g.
// `# executor_temperature:`) and an inline key (e.g. `{label:, path:}`) both count.
func TestConfigYAMLDocumentsEveryOption(t *testing.T) {
	raw, err := os.ReadFile("../../config.yaml")
	if err != nil {
		t.Fatalf("read config.yaml: %v", err)
	}
	text := string(raw)

	documented := func(key string) bool {
		// key: at a token boundary (line start, whitespace, `{` or `,`), allowing a
		// leading `#` so commented optional keys still count as documented.
		re := regexp.MustCompile(`(?m)(^|[\s{,])#?\s*` + regexp.QuoteMeta(key) + `\s*:`)
		return re.MatchString(text)
	}

	var missing []string
	var walk func(rt reflect.Type)
	walk = func(rt reflect.Type) {
		for i := 0; i < rt.NumField(); i++ {
			f := rt.Field(i)
			key := f.Tag.Get("mapstructure")
			if key == "" || key == "goals" { // goals are documented in goals.yaml
				continue
			}
			if !documented(key) {
				missing = append(missing, key)
			}
			ft := f.Type
			for ft.Kind() == reflect.Ptr || ft.Kind() == reflect.Slice {
				ft = ft.Elem()
			}
			// Recurse only into nested config structs (skips time.Duration, string, …).
			if ft.Kind() == reflect.Struct && ft.PkgPath() == rt.PkgPath() {
				walk(ft)
			}
		}
	}
	walk(reflect.TypeOf(Config{}))

	if len(missing) > 0 {
		t.Fatalf("config.yaml is missing documentation for option(s): %v\n"+
			"add each as a key (a commented example is fine) so the committed config stays a complete reference", missing)
	}
}
