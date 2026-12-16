# assets/backgrounds/

Background assets used as replacements for the original video background.

- `default_studio.png` — the default professional studio background
  (dark charcoal-grey textured wall, soft centre light, darkened edges,
  no text/logos/objects). It is a procedurally generated original asset
  (`generate_default_studio` in `compositing/background.py`); it is not
  hand-authored stock. This path is git-ignored: a user-supplied image
  placed here (e.g. a licensed studio backdrop of your own) is used as-is
  and never committed — never commit third-party stock imagery here.
- Additional user backgrounds (images or videos) may be placed here or
  referenced from `config/user_settings.yaml` via `background.default_asset`.
