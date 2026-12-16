# assets/backgrounds/

Background assets used as replacements for the original video background.

- `default_studio.png` — the default professional studio background
  (dark charcoal-grey textured wall, soft centre light, darkened edges,
  no text/logos/objects). It is a procedurally generated original asset
  (`generate_default_studio` in `compositing/background.py`); it is not
  hand-authored stock. This path is git-ignored: a user-supplied image
  placed here (e.g. a licensed studio backdrop of your own) is used as-is
  and never committed — never commit third-party stock imagery here.
  Reference: Freepik (now Magnific) premium licences expressly prohibit
  redistributing the file or making it available for download
  ([Terms of Use §8.1](https://freepik.com/legal/terms-of-use)) —
  attribution does not change that; use such images only locally, in your
  own productions.
- Additional user backgrounds (images or videos) may be placed here or
  referenced from `config/user_settings.yaml` via `background.default_asset`.
