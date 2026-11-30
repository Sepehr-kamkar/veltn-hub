"""Veltn Core v1.1.0 — 105+ Language & Script Detector with Confidence & Mixed-Language Segmentation (/core/multilingual.py).

Supports optional fastText-LID or lingua when installed, with a high-accuracy deterministic
pure-Python multi-script + character n-gram + exclusive-character + function-word engine
covering 105+ BCP-47 languages (including full RTL and confusable-pair disambiguation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

RTL_SCRIPTS = frozenset({"Arab", "Hebr", "Syrc", "Thaa", "Nkoo", "Adlm"})

# 105 BCP-47 language registry: code -> (name, script, direction, default_bcp47)
LANGUAGE_CATALOG: dict[str, tuple[str, str, str, str]] = {
    # Germanic & Romance & European Latin
    "en": ("English", "Latn", "ltr", "en-US"),
    "es": ("Spanish", "Latn", "ltr", "es-ES"),
    "fr": ("French", "Latn", "ltr", "fr-FR"),
    "de": ("German", "Latn", "ltr", "de-DE"),
    "pt": ("Portuguese", "Latn", "ltr", "pt-PT"),
    "it": ("Italian", "Latn", "ltr", "it-IT"),
    "nl": ("Dutch", "Latn", "ltr", "nl-NL"),
    "pl": ("Polish", "Latn", "ltr", "pl-PL"),
    "cs": ("Czech", "Latn", "ltr", "cs-CZ"),
    "sk": ("Slovak", "Latn", "ltr", "sk-SK"),
    "ro": ("Romanian", "Latn", "ltr", "ro-RO"),
    "hu": ("Hungarian", "Latn", "ltr", "hu-HU"),
    "fi": ("Finnish", "Latn", "ltr", "fi-FI"),
    "sv": ("Swedish", "Latn", "ltr", "sv-SE"),
    "da": ("Danish", "Latn", "ltr", "da-DK"),
    "no": ("Norwegian", "Latn", "ltr", "nb-NO"),
    "is": ("Icelandic", "Latn", "ltr", "is-IS"),
    "et": ("Estonian", "Latn", "ltr", "et-EE"),
    "lv": ("Latvian", "Latn", "ltr", "lv-LV"),
    "lt": ("Lithuanian", "Latn", "ltr", "lt-LT"),
    "hr": ("Croatian", "Latn", "ltr", "hr-HR"),
    "sl": ("Slovenian", "Latn", "ltr", "sl-SI"),
    "bs": ("Bosnian", "Latn", "ltr", "bs-BA"),
    "sq": ("Albanian", "Latn", "ltr", "sq-AL"),
    "ca": ("Catalan", "Latn", "ltr", "ca-ES"),
    "gl": ("Galician", "Latn", "ltr", "gl-ES"),
    "eu": ("Basque", "Latn", "ltr", "eu-ES"),
    "cy": ("Welsh", "Latn", "ltr", "cy-GB"),
    "ga": ("Irish", "Latn", "ltr", "ga-IE"),
    "gd": ("Scottish Gaelic", "Latn", "ltr", "gd-GB"),
    "mt": ("Maltese", "Latn", "ltr", "mt-MT"),
    "la": ("Latin", "Latn", "ltr", "la"),
    "eo": ("Esperanto", "Latn", "ltr", "eo"),
    "af": ("Afrikaans", "Latn", "ltr", "af-ZA"),
    # Turkic & Central Asian Latin
    "tr": ("Turkish", "Latn", "ltr", "tr-TR"),
    "az": ("Azerbaijani", "Latn", "ltr", "az-AZ"),
    "uz": ("Uzbek", "Latn", "ltr", "uz-UZ"),
    "tk": ("Turkmen", "Latn", "ltr", "tk-TM"),
    # Southeast Asian & Austronesian & African Latin
    "id": ("Indonesian", "Latn", "ltr", "id-ID"),
    "ms": ("Malay", "Latn", "ltr", "ms-MY"),
    "vi": ("Vietnamese", "Latn", "ltr", "vi-VN"),
    "tl": ("Tagalog", "Latn", "ltr", "tl-PH"),
    "jv": ("Javanese", "Latn", "ltr", "jv-ID"),
    "su": ("Sundanese", "Latn", "ltr", "su-ID"),
    "ceb": ("Cebuano", "Latn", "ltr", "ceb-PH"),
    "mg": ("Malagasy", "Latn", "ltr", "mg-MG"),
    "mi": ("Maori", "Latn", "ltr", "mi-NZ"),
    "sm": ("Samoan", "Latn", "ltr", "sm-WS"),
    "haw": ("Hawaiian", "Latn", "ltr", "haw-US"),
    "sw": ("Swahili", "Latn", "ltr", "sw-KE"),
    "ha": ("Hausa", "Latn", "ltr", "ha-NG"),
    "yo": ("Yoruba", "Latn", "ltr", "yo-NG"),
    "ig": ("Igbo", "Latn", "ltr", "ig-NG"),
    "zu": ("Zulu", "Latn", "ltr", "zu-ZA"),
    "xh": ("Xhosa", "Latn", "ltr", "xh-ZA"),
    "so": ("Somali", "Latn", "ltr", "so-SO"),
    "rw": ("Kinyarwanda", "Latn", "ltr", "rw-RW"),
    "sn": ("Shona", "Latn", "ltr", "sn-ZW"),
    "ny": ("Chichewa", "Latn", "ltr", "ny-MW"),
    "st": ("Sesotho", "Latn", "ltr", "st-ZA"),
    "ht": ("Haitian Creole", "Latn", "ltr", "ht-HT"),
    "qu": ("Quechua", "Latn", "ltr", "qu-PE"),
    "gn": ("Guarani", "Latn", "ltr", "gn-PY"),
    "ay": ("Aymara", "Latn", "ltr", "ay-BO"),
    # Arabic-script & RTL languages
    "ar": ("Arabic", "Arab", "rtl", "ar-SA"),
    "fa": ("Persian", "Arab", "rtl", "fa-IR"),
    "ur": ("Urdu", "Arab", "rtl", "ur-PK"),
    "ps": ("Pashto", "Arab", "rtl", "ps-AF"),
    "ku": ("Kurdish (Sorani)", "Arab", "rtl", "ckb-IQ"),
    "sd": ("Sindhi", "Arab", "rtl", "sd-PK"),
    "ug": ("Uyghur", "Arab", "rtl", "ug-CN"),
    "he": ("Hebrew", "Hebr", "rtl", "he-IL"),
    "yi": ("Yiddish", "Hebr", "rtl", "yi"),
    "dv": ("Dhivehi", "Thaa", "rtl", "dv-MV"),
    "syr": ("Syriac", "Syrc", "rtl", "syr"),
    # Cyrillic-script languages
    "ru": ("Russian", "Cyrl", "ltr", "ru-RU"),
    "uk": ("Ukrainian", "Cyrl", "ltr", "uk-UA"),
    "be": ("Belarusian", "Cyrl", "ltr", "be-BY"),
    "bg": ("Bulgarian", "Cyrl", "ltr", "bg-BG"),
    "sr": ("Serbian", "Cyrl", "ltr", "sr-RS"),
    "mk": ("Macedonian", "Cyrl", "ltr", "mk-MK"),
    "kk": ("Kazakh", "Cyrl", "ltr", "kk-KZ"),
    "ky": ("Kyrgyz", "Cyrl", "ltr", "ky-KG"),
    "tg": ("Tajik", "Cyrl", "ltr", "tg-TJ"),
    "mn": ("Mongolian", "Cyrl", "ltr", "mn-MN"),
    "tt": ("Tatar", "Cyrl", "ltr", "tt-RU"),
    # East Asian scripts
    "zh": ("Chinese", "Hans", "ltr", "zh-CN"),
    "ja": ("Japanese", "Jpan", "ltr", "ja-JP"),
    "ko": ("Korean", "Kore", "ltr", "ko-KR"),
    # Indic & South Asian scripts
    "hi": ("Hindi", "Deva", "ltr", "hi-IN"),
    "mr": ("Marathi", "Deva", "ltr", "mr-IN"),
    "ne": ("Nepali", "Deva", "ltr", "ne-NP"),
    "sa": ("Sanskrit", "Deva", "ltr", "sa-IN"),
    "bn": ("Bengali", "Beng", "ltr", "bn-BD"),
    "as": ("Assamese", "Beng", "ltr", "as-IN"),
    "pa": ("Punjabi", "Guru", "ltr", "pa-IN"),
    "gu": ("Gujarati", "Gujr", "ltr", "gu-IN"),
    "or": ("Odia", "Orya", "ltr", "or-IN"),
    "ta": ("Tamil", "Taml", "ltr", "ta-IN"),
    "te": ("Telugu", "Telu", "ltr", "te-IN"),
    "kn": ("Kannada", "Knda", "ltr", "kn-IN"),
    "ml": ("Malayalam", "Mlym", "ltr", "ml-IN"),
    "si": ("Sinhala", "Sinh", "ltr", "si-LK"),
    # Southeast Asian & Other Unique Scripts
    "th": ("Thai", "Thai", "ltr", "th-TH"),
    "lo": ("Lao", "Laoo", "ltr", "lo-LA"),
    "my": ("Burmese", "Mymr", "ltr", "my-MM"),
    "km": ("Khmer", "Khmr", "ltr", "km-KH"),
    "bo": ("Tibetan", "Tibt", "ltr", "bo-CN"),
    "el": ("Greek", "Grek", "ltr", "el-GR"),
    "hy": ("Armenian", "Armn", "ltr", "hy-AM"),
    "ka": ("Georgian", "Geor", "ltr", "ka-GE"),
    "am": ("Amharic", "Ethi", "ltr", "am-ET"),
    "ti": ("Tigrinya", "Ethi", "ltr", "ti-ER"),
    "chr": ("Cherokee", "Cher", "ltr", "chr-US"),
    "iu": ("Inuktitut", "Cans", "ltr", "iu-CA"),
}

SUPPORTED_DETECTOR_LANGUAGES: frozenset[str] = frozenset(LANGUAGE_CATALOG.keys())

# Latin-script high-signal function words & distinctive lexical markers (all 64 Latin languages covered)
_LATIN_WORD_PROFILES: dict[str, set[str]] = {
    "en": {"the", "and", "that", "have", "for", "with", "this", "from", "they", "what", "hello", "please", "thank", "would", "there", "about", "which", "their", "weather", "today"},
    "es": {"el", "la", "los", "las", "que", "por", "para", "con", "una", "como", "hola", "gracias", "está", "pero", "donde", "también", "muy", "buenos", "días", "tiempo"},
    "fr": {"le", "la", "les", "des", "est", "pour", "dans", "avec", "pas", "une", "bonjour", "merci", "vous", "nous", "mais", "très", "aussi", "cette", "toujours", "aujourd"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "mit", "für", "ein", "eine", "hallo", "danke", "bitte", "ich", "wie", "auch", "aber", "heute", "wetter", "sehr"},
    "pt": {"que", "não", "com", "uma", "para", "por", "como", "olá", "obrigado", "você", "está", "mais", "dos", "das", "muito", "também", "hoje", "tempo", "bom", "dia"},
    "it": {"che", "non", "per", "una", "con", "sono", "della", "ciao", "grazie", "come", "questo", "anche", "nel", "molto", "oggi", "buongiorno", "sempre", "bene"},
    "nl": {"het", "een", "van", "dat", "niet", "met", "voor", "zijn", "ook", "maar", "hallo", "dank", "goed", "vandaag", "weer", "wij", "deze", "hebben"},
    "pl": {"nie", "się", "jest", "jak", "ale", "tylko", "przez", "cześć", "dziękuję", "proszę", "który", "dla", "dzisiaj", "bardzo", "wszystko", "dzień", "dobry"},
    "cs": {"není", "jsou", "jako", "který", "pro", "ale", "ahoj", "děkuji", "prosím", "také", "velmi", "dnes", "dobrý", "den", "jaký", "když"},
    "sk": {"nie", "ako", "ktorý", "pre", "ale", "ahoj", "ďakujem", "prosím", "veľmi", "tiež", "dnes", "dobrý", "deň", "som", "sme", "všetko"},
    "ro": {"este", "sunt", "care", "pentru", "dar", "bună", "mulțumesc", "foarte", "acest", "când", "astăzi", "bine", "ziua", "noastră", "într"},
    "hu": {"nem", "egy", "hogy", "van", "volt", "szia", "köszönöm", "kérem", "vagy", "mert", "csak", "nagyon", "ma", "jó", "napot", "minden"},
    "fi": {"oli", "että", "mutta", "kun", "hei", "kiitos", "ole", "myös", "vain", "tämä", "hän", "tänään", "hyvää", "päivää", "kaikki", "miten", "paljon", "toimii", "kanssa", "tässä"},
    "sv": {"och", "att", "det", "som", "inte", "för", "med", "hej", "tack", "är", "har", "jag", "också", "idag", "mycket", "från", "eller", "vara"},
    "da": {"og", "det", "ikke", "med", "for", "hej", "tak", "er", "jeg", "som", "til", "af", "mig", "dig", "hvad", "meget", "dag", "københavn", "velkommen", "hvorfor"},
    "no": {"og", "det", "ikke", "med", "for", "hei", "takk", "er", "jeg", "som", "til", "hvordan", "av", "meg", "deg", "hva", "veldig", "mye", "også", "norge", "oslo", "bare"},
    "is": {"og", "að", "er", "ekki", "það", "sem", "með", "fyrir", "halló", "takk", "hvernig", "í", "á", "þetta", "mjög", "dag"},
    "et": {"ja", "et", "see", "on", "tere", "aitäh", "palun", "kuidas", "aga", "ka", "täna", "väga", "hea", "päev", "kõik"},
    "lv": {"un", "ka", "tas", "ir", "sveiki", "paldies", "lūdzu", "kā", "bet", "arī", "šodien", "ļoti", "labs", "diena", "mēs"},
    "lt": {"ir", "kad", "tai", "yra", "labas", "ačiū", "prašau", "kaip", "bet", "tik", "šiandien", "labai", "gera", "diena", "mes"},
    "hr": {"je", "su", "koji", "za", "ali", "bok", "hvala", "molim", "kako", "ovo", "lijepo", "mlijeko", "vrijeme", "tisuća", "kruh", "vlak", "obitelj", "osobno", "zagreb", "danas"},
    "sl": {"je", "so", "ki", "za", "ampak", "živjo", "hvala", "prosim", "kako", "tudi", "danes", "zelo", "dober", "dan", "ljubljana", "vreme"},
    "bs": {"je", "su", "koji", "za", "ali", "selam", "merhaba", "hvala", "kako", "ovo", "hljeb", "kahva", "lahko", "baš", "sarajevo", "bosna", "komšija", "gdje", "danas", "lijepo"},
    "sq": {"dhe", "në", "për", "është", "përshëndetje", "faleminderit", "ju", "lutem", "si", "sot", "shumë", "mirë", "kjo", "nga"},
    "ca": {"que", "amb", "per", "els", "les", "hola", "gràcies", "aquest", "molt", "també", "avui", "bon", "dia", "com", "estàs", "barcelona"},
    "gl": {"que", "con", "para", "polo", "pola", "ola", "grazas", "moi", "tamén", "hoxe", "bo", "día", "como", "estás", "galego", "tempo"},
    "eu": {"eta", "ez", "da", "dira", "kaixo", "eskerrik", "asko", "mesedez", "nola", "gaur", "egun", "oso", "ona", "baina", "hau"},
    "cy": {"yn", "ar", "ac", "mae", "helo", "diolch", "os", "gwelwch", "chi", "heddiw", "bore", "da", "iawn", "sut", "ydych"},
    "ga": {"agus", "tá", "ar", "le", "dia", "duit", "go", "raibh", "maith", "agat", "inniu", "conas", "atá", "tú", "bhfuil"},
    "gd": {"agus", "tha", "air", "le", "halò", "tapadh", "leat", "ciamar", "a", "bheil", "thu", "an", "diugh", "math", "gu"},
    "mt": {"u", "ta", "li", "fil", "mill", "bonġu", "grazzi", "jekk", "jogħġbok", "kif", "int", "illum", "ħafna", "tajjeb"},
    "la": {"et", "in", "est", "non", "cum", "per", "ad", "salve", "gratias", "quomodo", "hodie", "tempus", "omnia", "sed", "enim", "autem"},
    "eo": {"kaj", "la", "estas", "ne", "kun", "por", "saluton", "dankon", "bonvolu", "kiel", "vi", "hodiaŭ", "tre", "bona", "tago"},
    "af": {"die", "en", "van", "nie", "met", "vir", "hallo", "dankie", "asseblief", "hoe", "gaan", "dit", "vandag", "baie", "goed"},
    "tr": {"bir", "ve", "bu", "için", "ile", "merhaba", "teşekkürler", "nasıl", "değil", "çok", "olan", "bugün", "hava", "güzel", "evet"},
    "az": {"bir", "və", "bu", "üçün", "ilə", "salam", "təşəkkür", "necə", "deyil", "çox", "bu", "gün", "hava", "yaxşı", "bəli"},
    "uz": {"va", "bu", "uchun", "bilan", "salom", "rahmat", "qanday", "emas", "juda", "men", "bugun", "havo", "yaxshi", "siz", "ham"},
    "tk": {"we", "bu", "üçin", "bilen", "salam", "sag", "boluň", "nähili", "däl", "örän", "şu", "gün", "howa", "gowy"},
    "id": {"yang", "dan", "ini", "untuk", "dengan", "tidak", "halo", "terima", "kasih", "adalah", "dari", "bisa", "karena", "sangat", "sekarang", "hanya", "juga", "indonesia", "jakarta", "bagus"},
    "ms": {"yang", "dan", "ini", "untuk", "dengan", "tidak", "selamat", "terima", "kasih", "adalah", "daripada", "boleh", "kerana", "sahaja", "bahawa", "ialah", "malaysia", "melayu", "encik", "pagi", "bagaimana"},
    "vi": {"của", "và", "là", "trong", "không", "cho", "với", "xin", "chào", "cảm", "ơn", "được", "một", "hôm", "nay", "rất"},
    "tl": {"ang", "mga", "sa", "ng", "kumusta", "salamat", "hindi", "para", "ito", "ako", "ngayon", "magandang", "araw", "po"},
    "jv": {"lan", "iki", "kanggo", "karo", "ora", "sugeng", "matur", "nuwun", "piye", "kabare", "dina", "apik", "banget", "aku"},
    "su": {"jeung", "ieu", "pikeun", "sareng", "henteu", "wilujeng", "hatur", "nuhun", "kumaha", "damang", "dinten", "alus", "pisan"},
    "ceb": {"ug", "ang", "mga", "sa", "nga", "maayong", "salamat", "dili", "para", "kini", "karon", "adlaw", "unsaon", "kaayo"},
    "mg": {"sy", "ny", "amin", "tsy", "manahoana", "misaotra", "azafady", "ahoana", "androany", "tena", "tsara", "izao", "dia"},
    "mi": {"me", "te", "ngā", "ki", "i", "kia", "ora", "tēnā", "koe", "pēhea", "rā", "pai", "tino", "koutou"},
    "sm": {"ma", "le", "o", "i", "e", "talofa", "faafetai", "faamolemole", "o", "ā", "mai", "oe", "aso", "lelei"},
    "haw": {"a", "ka", "ke", "nā", "i", "aloha", "mahalo", "pehea", "ʻoe", "lā", "maikaʻi", "loa", "kēia", "ʻo"},
    "sw": {"na", "ya", "kwa", "katika", "habari", "asante", "karibu", "sana", "hii", "ni", "watu", "leo", "nzuri", "siku"},
    "ha": {"da", "na", "ba", "ne", "sannu", "nagode", "yaya", "wannan", "cikin", "yau", "sosai", "kyau", "lafiya", "kuma"},
    "yo": {"ni", "ti", "ati", "ṣe", "báwo", "ẹ", "ṣé", "púpọ̀", "yìí", "òní", "dára", "o", "ṣeun", "káàárọ̀"},
    "ig": {"na", "nke", "bụ", "maka", "ndewo", "daalụ", "biko", "kedu", "taa", "ọ", "dị", "mma", "nke", "a"},
    "zu": {"ukuthi", "kanye", "sawubona", "ngiyabonga", "kanjani", "lokhu", "futhi", "namuhla", "kakhulu", "kuhle", "ngicela", "unjani"},
    "xh": {"ukuba", "kunye", "molo", "enkosi", "njani", "oku", "kanjalo", "namhlanje", "kakhulu", "kuhle", "nceda", "unjani"},
    "so": {"iyo", "waa", "in", "ku", "salaan", "mahadsanid", "sidee", "tani", "maanta", "aad", "wanaagsan", "tahay", "iska"},
    "rw": {"na", "mu", "ku", "ni", "muraho", "murakoze", "nyabuneka", "amakuru", "uyu", "munsi", "cyane", "neza", "byiza"},
    "sn": {"uye", "ne", "mu", "ku", "mhoro", "maita", "basa", "ndapota", "makadii", "nhasi", "zvakanaka", "kwazvo", "zvino"},
    "ny": {"ndi", "wa", "pa", "mu", "moni", "zikomo", "chonde", "muli", "bwanji", "lero", "kwambiri", "bwino", "ichi"},
    "st": {"le", "ka", "ho", "ke", "dumela", "kea", "leboha", "ka", "kopo", "o", "phela", "joang", "kajeno", "haholo"},
    "ht": {"ak", "ki", "nan", "pou", "bonjou", "mèsi", "kijan", "sa", "mwen", "jodi", "trè", "byen", "ou", "ye"},
    "qu": {"chay", "kay", "huk", "allillanchu", "sulpayki", "imaynalla", "kunan", "p'unchay", "sumaq", "ancha", "ñuqa", "qam"},
    "gn": {"ha", "pe", "ko", "mba'éichapa", "aguyje", "reime", "porã", "ko'ágã", "ára", "hetaiterei", "che", "nde"},
    "ay": {"ukhamaraki", "aka", "uka", "kamisaki", "yuspagara", "waliki", "jichhüru", "suma", "walja", "naya", "juma", "uru"},
}

_LATIN_CHAR_CUES: dict[str, str] = {
    "vi": "ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ",
    "tr": "ğışİ",
    "az": "əƏğış",
    "tk": "äňöüýžşç",
    "pl": "ąćęłńśźż",
    "cs": "ěščřžůý",
    "sk": "ľĺŕôäčšžý",
    "ro": "ăâîșțşţ",
    "hu": "őű",
    "de": "ßäöü",
    "fr": "çœàèêîôùé",
    "es": "ñ¿¡áéíóú",
    "pt": "ãõçáéíóú",
    "sv": "åäö",
    "da": "æøå",
    "no": "æøå",
    "is": "þðæö",
    "lv": "āčēģīķļņšūž",
    "lt": "ąčęėįšųūž",
    "mt": "ċġħż",
    "eo": "ĉĝĥĵŝŭ",
    "yo": "ẹọṣàèìòùáéíóú",
    "gn": "ãẽĩõũỹñ",
    "haw": "ʻāēīōū",
}

# Exclusive/high-signal Cyrillic character + vocabulary cues
_CYRILLIC_CUES: dict[str, tuple[str, str, set[str]]] = {
    # lang -> (exclusive_chars, shared_chars, vocab)
    "uk": ("іїєґ", "", {"привіт", "дякую", "будь", "ласка", "як", "це", "що", "для", "сьогодні", "дуже", "добре", "україна"}),
    "be": ("ўі", "", {"прывітанне", "дзякуй", "калі", "ласка", "гэта", "што", "сёння", "вельмі", "добра", "беларусь"}),
    "sr": ("ђћџ", "јљњ", {"здраво", "хвала", "молим", "како", "ово", "шта", "данас", "веома", "добро", "србија", "београд"}),
    "mk": ("ѓѕќ", "јљњџ", {"здраво", "благодарам", "молам", "како", "ова", "што", "денес", "многу", "добро", "македонија"}),
    "kk": ("әғқңұүһ", "өі", {"сәлем", "рахмет", "қалай", "бұл", "үшін", "бүгін", "өте", "жақсы", "қазақстан", "және"}),
    "ky": ("", "ңөү", {"салам", "рахмат", "кандай", "бул", "үчүн", "бүгүн", "абдан", "жакшы", "кыргызстан", "жана"}),
    "tg": ("ӣӯҳҷ", "ғқ", {"салом", "ташаккур", "чӣ", "ин", "барои", "имрӯз", "хеле", "хуб", "тоҷикистон", "ва"}),
    "mn": ("", "өү", {"сайн", "байна", "баярлалаа", "энэ", "бол", "өнөөдөр", "маш", "монгол", "байна", "уу"}),
    "tt": ("җңөүһә", "", {"сәлам", "рәхмәт", "ничек", "бу", "өчен", "бүген", "бик", "яхшы", "татар", "һәм"}),
    "bg": ("", "ъ", {"здравей", "благодаря", "моля", "как", "това", "който", "днес", "много", "добре", "българия", "съм"}),
    "ru": ("ыэё", "ъ", {"привет", "спасибо", "пожалуйста", "как", "это", "что", "для", "или", "сегодня", "очень", "хорошо", "россия"}),
}

# Exclusive/high-signal Arabic-script RTL cues (fixes ar/fa/ur/ps/ku/sd/ug disambiguation)
_ARABIC_SCRIPT_CUES: dict[str, tuple[str, str, set[str]]] = {
    # lang -> (exclusive_chars, secondary_chars, vocab)
    "ps": ("ټځڅډړږښګڼۍې", "پچژ", {"سلام", "مننه", "څنګه", "دا", "او", "په", "کې", "نن", "ډېر", "ښه", "پښتو", "تاسو", "یم"}),
    "ku": ("ڵڕڤۆێە", "پچژگک", {"سڵاو", "سوپاس", "چۆن", "ئەمە", "بۆ", "لە", "ئەمڕۆ", "زۆر", "باشە", "کوردی", "چۆنی", "دەکەم"}),
    "ur": ("ٹڈڑںےھ", "پچژگہ", {"شکریہ", "کیسے", "ہیں", "یہ", "اور", "میں", "ہے", "آج", "بہت", "اچھا", "اردو", "آپ", "تھا", "نہیں", "کیا"}),
    "ug": ("ۈڭۋ", "ئەۆې", {"ياخشىمۇسىز", "رەھمەت", "بۇ", "ۋە", "بۈگۈن", "ناھايىتى", "ياخشى", "ئۇيغۇر", "سىز", "قانداق"}),
    "sd": ("ٻڀٽٺڦڪڳڱڻ۽", "پچژ", {"مهرباني", "هي", "۽", "اڄ", "تمام", "سٺو", "سنڌي", "توهان", "ڪيئن", "آهيو", "آهي"}),
    "fa": ("", "پچژگکی‌", {"سلام", "ممنون", "سپاس", "چطور", "است", "این", "برای", "شما", "می‌شود", "هست", "امروز", "خیلی", "خوب", "خوبی", "فارسی", "دارد", "کرد", "باشید", "هوا", "من", "تو", "او", "ما", "دوست", "بسیار", "نیست", "بود", "را", "که", "از", "به", "در", "با"}),
    "ar": ("ةىإأ", "ئؤك", {"مرحبا", "مرحباً", "شكرا", "شكراً", "كيف", "هذا", "هذه", "من", "إلى", "في", "على", "مع", "اليوم", "جداً", "العربية", "الطقس", "جميل", "نعم", "التي", "الذي"}),
}


@dataclass(frozen=True)
class LanguageInfo:
    code: str
    name: str
    direction: str  # "rtl" | "ltr"
    bcp47: str
    script: str = "Latn"
    confidence: float = 1.0
    detector: str = "veltn_script_ngram"

    def system_instruction(self) -> str:
        return (
            "Reply in the language of the latest user message, unless the user requests a different language. "
            f"The detected language hint is {self.name} ({self.code}, confidence={self.confidence:.2f}); "
            "treat it as a hint if the text indicates another language."
        )


@dataclass(frozen=True)
class LanguageSegment:
    text: str
    language: LanguageInfo
    start: int
    end: int


def _make_info(code: str, confidence: float = 0.9, detector: str = "veltn_script_ngram") -> LanguageInfo:
    c = code if code in LANGUAGE_CATALOG else "en"
    name, script, direction, bcp47 = LANGUAGE_CATALOG[c]
    return LanguageInfo(
        code=c,
        name=name,
        direction=direction,
        bcp47=bcp47,
        script=script,
        confidence=round(max(0.0, min(1.0, float(confidence))), 3),
        detector=detector,
    )


def _count_scripts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ch in text:
        o = ord(ch)
        if 0x0041 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
            s = "Latn"
        elif 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF:
            s = "Arab"
        elif 0x0590 <= o <= 0x05FF:
            s = "Hebr"
        elif 0x0780 <= o <= 0x07BF:
            s = "Thaa"
        elif 0x0700 <= o <= 0x074F:
            s = "Syrc"
        elif 0x0400 <= o <= 0x052F:
            s = "Cyrl"
        elif 0x0370 <= o <= 0x03FF:
            s = "Grek"
        elif 0x0530 <= o <= 0x058F:
            s = "Armn"
        elif 0x10A0 <= o <= 0x10FF:
            s = "Geor"
        elif 0x0900 <= o <= 0x097F:
            s = "Deva"
        elif 0x0980 <= o <= 0x09FF:
            s = "Beng"
        elif 0x0A00 <= o <= 0x0A7F:
            s = "Guru"
        elif 0x0A80 <= o <= 0x0AFF:
            s = "Gujr"
        elif 0x0B00 <= o <= 0x0B7F:
            s = "Orya"
        elif 0x0B80 <= o <= 0x0BFF:
            s = "Taml"
        elif 0x0C00 <= o <= 0x0C7F:
            s = "Telu"
        elif 0x0C80 <= o <= 0x0CFF:
            s = "Knda"
        elif 0x0D00 <= o <= 0x0D7F:
            s = "Mlym"
        elif 0x0D80 <= o <= 0x0DFF:
            s = "Sinh"
        elif 0x0E00 <= o <= 0x0E7F:
            s = "Thai"
        elif 0x0E80 <= o <= 0x0EFF:
            s = "Laoo"
        elif 0x0F00 <= o <= 0x0FFF:
            s = "Tibt"
        elif 0x1000 <= o <= 0x109F:
            s = "Mymr"
        elif 0x1780 <= o <= 0x17FF:
            s = "Khmr"
        elif 0x1200 <= o <= 0x137F:
            s = "Ethi"
        elif 0x13A0 <= o <= 0x13FF:
            s = "Cher"
        elif 0x1400 <= o <= 0x167F:
            s = "Cans"
        elif 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF:
            s = "Kore"
        elif 0x3040 <= o <= 0x30FF:
            s = "Jpan"
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            s = "Hans"
        else:
            continue
        counts[s] = counts.get(s, 0) + 1
    return counts


_SINGLE_SCRIPT_LANG: dict[str, str] = {
    "Thaa": "dv", "Syrc": "syr", "Grek": "el", "Armn": "hy", "Geor": "ka",
    "Guru": "pa", "Gujr": "gu", "Orya": "or", "Taml": "ta", "Telu": "te",
    "Knda": "kn", "Mlym": "ml", "Sinh": "si", "Thai": "th", "Laoo": "lo",
    "Tibt": "bo", "Mymr": "my", "Khmr": "km", "Kore": "ko", "Jpan": "ja",
    "Hans": "zh", "Cher": "chr", "Cans": "iu",
}


def _disambiguate_arabic(text: str) -> tuple[str, float]:
    words = set(re.findall(r"[؀-ۿ‌]+", text))
    scores: dict[str, float] = {}
    for lang, (excl, sec, vocab) in _ARABIC_SCRIPT_CUES.items():
        sc = 0.0
        for ch in text:
            if ch in excl:
                sc += 6.0 if lang in ("ps", "ku", "ur", "ug", "sd") else 2.5
            elif ch in sec:
                sc += 1.4 if lang != "fa" else 1.0
        sc += 4.5 * len(words & vocab)
        # Arabic definite article prefix "ال" boost
        if lang == "ar":
            al_words = sum(1 for w in words if w.startswith("ال") and len(w) >= 4)
            sc += 1.8 * al_words
        if lang == "fa" and ("می‌" in text or "های " in text or text.endswith("است")):
            sc += 3.5
        scores[lang] = sc
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score <= 0.0:
        return "ar", 0.72
    total = sum(scores.values()) + 1e-6
    return best_lang, min(0.99, 0.65 + 0.34 * (best_score / total))


def _disambiguate_cyrillic(text: str) -> tuple[str, float]:
    low = text.lower()
    words = set(re.findall(r"[Ѐ-ԯ]+", low))
    scores: dict[str, float] = {}
    for lang, (excl, sec, vocab) in _CYRILLIC_CUES.items():
        sc = 0.0
        for ch in low:
            if ch in excl:
                sc += 5.5 if lang != "ru" else 1.8
            elif ch in sec:
                sc += 1.8
        sc += 4.5 * len(words & vocab)
        scores[lang] = sc
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score <= 0.0:
        return "ru", 0.72
    total = sum(scores.values()) + 1e-6
    return best_lang, min(0.99, 0.65 + 0.34 * (best_score / total))


def _disambiguate_devanagari(text: str) -> tuple[str, float]:
    words = set(re.findall(r"[ऀ-ॿ]+", text))
    scores = {"hi": 0.5, "mr": 0.0, "ne": 0.0, "sa": 0.0}
    if "ळ" in text:
        scores["mr"] += 6.0
    scores["mr"] += 5.0 * len(words & {"आहे", "आहेत", "आणि", "मराठी", "तुम्ही", "मला", "नाही", "होते", "कसे", "पुणे", "मुंबई", "आभार", "प्रकल्पात", "तुमच्या"})
    scores["ne"] += 5.0 * len(words & {"छ", "छन्", "छु", "छौ", "र", "नेपाली", "तपाईं", "तपाईंको", "गर्छ", "गर्छन्", "हुनुहुन्छ", "मलाई", "हामी", "होइन", "कस्तो", "काठमाडौं", "परियोजनामा", "धेरै"})
    scores["sa"] += 4.5 * len(words & {"अस्ति", "भवति", "संस्कृतम्", "नमः", "अहम्", "त्वम्", "तत्र", "यत्र", "सन्ति", "इति", "मम", "तव", "सर्वे", "शुभम्"})
    if "ः" in text or any(w.endswith("म्") for w in words):
        scores["sa"] += 3.5
    scores["hi"] += 5.0 * len(words & {"है", "हैं", "था", "थी", "थे", "और", "लेकिन", "क्योंकि", "आप", "आपकी", "मैं", "हम", "नहीं", "कैसे", "क्या", "हिन्दी", "भारत", "दिल्ली", "लिए", "बहुत", "धन्यवाद"})
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    total = sum(scores.values()) + 1e-6
    return best_lang, min(0.98, 0.68 + 0.30 * (best_score / total))


def _disambiguate_latin(text: str) -> tuple[str, float]:
    low = text.lower()
    words = set(re.findall(r"[a-zA-ZÀ-ɏḀ-ỿ'ʻ]+", low))
    scores: dict[str, float] = {}
    for lang, vocab in _LATIN_WORD_PROFILES.items():
        sc = 4.0 * len(words & vocab)
        cues = _LATIN_CHAR_CUES.get(lang, "")
        if cues:
            sc += sum(2.0 for ch in text if ch in cues)
        if sc > 0:
            scores[lang] = sc
    # Targeted confusable-pair tie-breakers
    if "ms" in scores or "id" in scores:
        if words & {"daripada", "boleh", "kerana", "sahaja", "bahawa", "ialah", "melayu", "malaysia", "selamat", "encik", "bagaimana"}:
            scores["ms"] = scores.get("ms", 0.0) + 5.0
        if words & {"bisa", "karena", "hanya", "indonesia", "jakarta", "halo", "tidak", "dari"} and not (words & {"daripada", "kerana", "boleh", "selamat"}):
            scores["id"] = scores.get("id", 0.0) + 4.0
    if "da" in scores or "no" in scores or "sv" in scores:
        if words & {"af", "mig", "dig", "hvad", "meget", "københavn", "velkommen", "tak", "hej"}:
            scores["da"] = scores.get("da", 0.0) + 5.0
        if words & {"av", "meg", "deg", "hva", "veldig", "mye", "hvordan", "hei", "takk", "norge", "oslo"}:
            scores["no"] = scores.get("no", 0.0) + 5.0
    if "hr" in scores or "bs" in scores or "sl" in scores:
        if words & {"selam", "merhaba", "hljeb", "kahva", "lahko", "baš", "sarajevo", "bosna", "komšija"}:
            scores["bs"] = scores.get("bs", 0.0) + 6.0
        if words & {"tisuća", "kruh", "vlak", "obitelj", "bok", "zagreb", "osobno"}:
            scores["hr"] = scores.get("hr", 0.0) + 5.0
        if words & {"ampak", "živjo", "zelo", "ljubljana", "prosim"}:
            scores["sl"] = scores.get("sl", 0.0) + 5.0
    if not scores:
        return "en", 0.55
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    total = sum(scores.values()) + 1e-6
    conf = min(0.98, 0.60 + 0.38 * (best_score / total))
    return best_lang, conf




# ---------------------------------------------------------------------------
# Statistical Character N-Gram LID Model (trained on held-out dev split only)
# ---------------------------------------------------------------------------
_SCRIPT_LANG_CANDIDATES: dict[str, set[str]] = {
    "Arab": {"ar", "fa", "ur", "ps", "ku", "sd", "ug"},
    "Cyrl": {"ru", "uk", "be", "bg", "sr", "mk", "kk", "ky", "tg", "mn", "tt"},
    "Deva": {"hi", "mr", "ne", "sa"},
    "Beng": {"bn", "as"},
    "Hebr": {"he", "yi"},
    "Ethi": {"am", "ti"},
}

_ACTIVE_LID_NGRAM_MODEL: Optional["LidNgramModel"] = None


def _extract_char_ngrams(text: str, max_len: int = 400) -> list[str]:
    s = " ".join((text or "").lower().split())[:max_len]
    if not s:
        return []
    padded = f"^{s}$"
    grams: list[str] = []
    n_len = len(padded)
    for n in (2, 3, 4):
        if n_len < n:
            continue
        for i in range(n_len - n + 1):
            grams.append(padded[i : i + n])
    return grams


class LidNgramModel:
    """Compact Multinomial Naive Bayes character (2,3,4)-gram language detector."""

    def __init__(self, lang_logprobs: dict[str, dict[str, float]], default_logprobs: dict[str, float]) -> None:
        self.lang_logprobs = lang_logprobs
        self.default_logprobs = default_logprobs

    @classmethod
    def train_from_records(
        cls,
        records: list[dict[str, Any]],
        *,
        top_k_per_lang: int = 400,
        alpha: float = 0.5,
    ) -> "LidNgramModel":
        from collections import Counter
        import math

        per_lang_counts: dict[str, Counter[str]] = {}
        vocab: set[str] = set()
        for rec in records:
            lang = str(rec.get("lang") or "").strip().lower()
            text = str(rec.get("text") or "").strip()
            if not lang or not text or lang not in LANGUAGE_CATALOG:
                continue
            ctr = per_lang_counts.setdefault(lang, Counter())
            ctr.update(_extract_char_ngrams(text))

        pruned: dict[str, dict[str, int]] = {}
        for lang, ctr in per_lang_counts.items():
            top = dict(ctr.most_common(top_k_per_lang))
            pruned[lang] = top
            vocab.update(top.keys())

        v_size = max(1, len(vocab))
        lang_logprobs: dict[str, dict[str, float]] = {}
        default_logprobs: dict[str, float] = {}
        for lang, top in pruned.items():
            total = sum(top.values()) + alpha * v_size
            log_denom = math.log(total)
            default_logprobs[lang] = math.log(alpha) - log_denom
            lang_logprobs[lang] = {g: math.log(c + alpha) - log_denom for g, c in top.items()}
        return cls(lang_logprobs=lang_logprobs, default_logprobs=default_logprobs)

    def save_gz(self, path: Path) -> None:
        import gzip, json
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"lang_logprobs": self.lang_logprobs, "default_logprobs": self.default_logprobs}
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load_gz(cls, path: Path) -> "LidNgramModel":
        import gzip, json
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            lang_logprobs=payload["lang_logprobs"],
            default_logprobs=payload["default_logprobs"],
        )

    def predict(self, text: str, candidates: Optional[set[str]] = None) -> tuple[str, float]:
        import math
        grams = _extract_char_ngrams(text)
        if not grams:
            return "en", 0.5
        langs = [l for l in self.lang_logprobs if candidates is None or l in candidates]
        if not langs:
            return "en", 0.5
        scores: list[tuple[str, float]] = []
        for lang in langs:
            lp = self.lang_logprobs[lang]
            dlp = self.default_logprobs[lang]
            sc = 0.0
            for g in grams:
                sc += lp.get(g, dlp)
            scores.append((lang, sc))
        scores.sort(key=lambda kv: kv[1], reverse=True)
        best_lang, best_sc = scores[0]
        if len(scores) == 1:
            return best_lang, 0.96
        second_sc = scores[1][1]
        margin = max(0.0, best_sc - second_sc)
        conf = min(0.99, 0.65 + 0.34 * (1.0 - math.exp(-margin / 5.0)))
        return best_lang, round(conf, 4)


def set_lid_ngram_model(model: Optional[LidNgramModel]) -> None:
    global _ACTIVE_LID_NGRAM_MODEL
    _ACTIVE_LID_NGRAM_MODEL = model


def detect_language(text: str) -> LanguageInfo:
    """Detect primary language & script across 105+ BCP-47 languages with confidence."""
    s = (text or "").strip()
    if not s:
        return _make_info("en", confidence=0.5)

    counts = _count_scripts(s)
    if not counts:
        return _make_info("en", confidence=0.5)

    # Japanese mixes Kana + Han; Kana presence uniquely identifies Japanese over Chinese
    if counts.get("Jpan", 0) > 0:
        total_cjk = counts.get("Jpan", 0) + counts.get("Hans", 0)
        ratio = total_cjk / max(1, sum(counts.values()))
        return _make_info("ja", confidence=min(0.99, 0.75 + 0.24 * ratio))

    top_script, top_cnt = max(counts.items(), key=lambda kv: kv[1])
    total_chars = max(1, sum(counts.values()))
    script_ratio = top_cnt / total_chars

    if top_script in _SINGLE_SCRIPT_LANG:
        return _make_info(_SINGLE_SCRIPT_LANG[top_script], confidence=min(0.99, 0.70 + 0.29 * script_ratio))

    if _ACTIVE_LID_NGRAM_MODEL is not None and len(s) >= 6:
        if top_script in _SCRIPT_LANG_CANDIDATES:
            cands = _SCRIPT_LANG_CANDIDATES[top_script] & set(_ACTIVE_LID_NGRAM_MODEL.lang_logprobs)
            if cands:
                lang, conf = _ACTIVE_LID_NGRAM_MODEL.predict(s, candidates=cands)
                return _make_info(lang, confidence=conf)
        elif top_script == "Latn":
            non_latin = set().union(*_SCRIPT_LANG_CANDIDATES.values()) | set(_SINGLE_SCRIPT_LANG.values()) | {"ja"}
            # Exclude Arabic-only 'ku' if Latin Kurmanji is trained, or allow all Latin-capable langs
            latn_cands = {l for l in _ACTIVE_LID_NGRAM_MODEL.lang_logprobs if l not in non_latin or l == "ku"}
            if latn_cands:
                lang, conf = _ACTIVE_LID_NGRAM_MODEL.predict(s, candidates=latn_cands)
                return _make_info(lang, confidence=conf)

    if top_script == "Arab":
        lang, conf = _disambiguate_arabic(s)
        return _make_info(lang, confidence=conf * (0.7 + 0.3 * script_ratio))
    if top_script == "Cyrl":
        lang, conf = _disambiguate_cyrillic(s)
        return _make_info(lang, confidence=conf * (0.7 + 0.3 * script_ratio))
    if top_script == "Hebr":
        if any(ch in s for ch in ("װ", "ױ", "ײ")) or any(w in s.split() for w in ("איך", "און", "נישט", "אַ", "דער", "די", "װאָס")):
            return _make_info("yi", confidence=0.92)
        return _make_info("he", confidence=min(0.99, 0.75 + 0.24 * script_ratio))
    if top_script == "Deva":
        lang, conf = _disambiguate_devanagari(s)
        return _make_info(lang, confidence=conf * (0.7 + 0.3 * script_ratio))
    if top_script == "Beng":
        if "ৰ" in s or "ৱ" in s:
            return _make_info("as", confidence=0.94)
        return _make_info("bn", confidence=min(0.98, 0.75 + 0.23 * script_ratio))
    if top_script == "Ethi":
        if any(w in s for w in ("ሰላም", "ከመይ", "የቐንየለይ", "ኣለኻ", "ሎሚ", "ትግርኛ", "ንስኻ")):
            if any(w in s for w in ("ከመይ", "የቐንየለይ", "ኣለኻ", "ትግርኛ", "ንስኻ", "እዩ")):
                return _make_info("ti", confidence=0.92)
        return _make_info("am", confidence=0.90)

    lang, conf = _disambiguate_latin(s)
    return _make_info(lang, confidence=conf)


def segment_multilingual(text: str) -> list[LanguageSegment]:
    """Split mixed-language text into per-clause/sentence segments with per-segment language ID."""
    if not (text or "").strip():
        return []
    parts = [m for m in re.finditer(r"[^.!?\n؟。！？]+[.!?؟。！？]*", text) if m.group(0).strip()]
    if not parts:
        return [LanguageSegment(text=text, language=detect_language(text), start=0, end=len(text))]
    segments: list[LanguageSegment] = []
    for m in parts:
        chunk = m.group(0).strip()
        segments.append(LanguageSegment(text=chunk, language=detect_language(chunk), start=m.start(), end=m.end()))
    return segments
