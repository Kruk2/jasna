# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Localization: the language choice and the translated texts of the GUI and CLI."""

from jasna.locales.en import EN
from jasna.locales.zh import ZH
from jasna.locales.ja import JA
from jasna.locales.ko import KO
from jasna.locales.th import TH
from jasna.user_settings import update_settings, user_language


TRANSLATIONS = {
    "en": EN,
    "zh": ZH,
    "ja": JA,
    "ko": KO,
    "th": TH,
}


LANGUAGE_NAMES = {
    "en": "English",
    "zh": "简体中文",
    "ja": "日本語",
    "ko": "한국어",
    "th": "ไทย",
}


class LocaleManager:
    """Manages language selection and translation lookup."""

    def __init__(self):
        self._current_lang = user_language()

    def _save(self):
        update_settings(language=self._current_lang)

    @property
    def current_language(self) -> str:
        return self._current_lang

    @property
    def available_languages(self) -> list[str]:
        return list(LANGUAGE_NAMES.keys())

    def set_language(self, lang: str):
        """Set and persist the current language."""
        if lang not in TRANSLATIONS:
            lang = "en"
        self._current_lang = lang
        self._save()

    def get(self, key: str, **kwargs) -> str:
        """Get translation for key. Falls back to English if not found."""
        translations = TRANSLATIONS.get(self._current_lang, TRANSLATIONS["en"])
        text = translations.get(key)

        # Fallback to English
        if text is None:
            text = TRANSLATIONS["en"].get(key, key)

        # Format with kwargs
        if kwargs:
            text = text.format(**kwargs)

        return text

    def __call__(self, key: str, **kwargs) -> str:
        """Shorthand for get()."""
        return self.get(key, **kwargs)


_manager: LocaleManager | None = None


def get_locale() -> LocaleManager:
    """Get the global LocaleManager instance."""
    global _manager
    if _manager is None:
        _manager = LocaleManager()
    return _manager


def t(key: str, **kwargs) -> str:
    """Translate a key. Shorthand for get_locale().get(key)."""
    return get_locale().get(key, **kwargs)
