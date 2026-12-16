# assets/backgrounds/

Background assets used as replacements for the original video background.

- `default_studio_grey.png` / `default_studio_cream.png` — the two shipped
  default studio backgrounds at 1920×1080 (landscape 16:9): dark charcoal-grey
  textured (soft centre light, darkened edges) and warm cream-white darkening
  toward the sides. Both are original procedural renders from
  `generate_default_studio` in `compositing/background.py` — free to
  redistribute, no stock imagery involved. The same generator recreates them
  at any resolution (including 4K) on demand.
- `default_studio.png` (git-ignored) — local override slot: the pipeline
  generates the grey variant here at your video's native resolution when
  missing; a user-supplied image placed here (e.g. a licensed studio backdrop
  of your own) is used as-is and never committed — never commit third-party
  stock imagery here.
  Reference: Freepik (now Magnific) premium licences expressly prohibit
  redistributing the file or making it available for download
  ([Terms of Use §8.1](https://freepik.com/legal/terms-of-use)) —
  attribution does not change that; use such images only locally, in your
  own productions.
- Additional user backgrounds (images or videos) may be placed here or
  referenced from `config/user_settings.yaml` via `background.default_asset`.
