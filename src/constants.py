from pathlib import Path
import unicodedata

# PATH
ROOT_DIR = next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()),
    Path.cwd(),
)
RAW_DATA_P = ROOT_DIR / "data/raw/bookbuddy.plain"
DATA_DIR = ROOT_DIR / "data"
BASE_DATA_P = ROOT_DIR / "data/base/bookbuddy.parquet"
PROFILE_REPORT_P = ROOT_DIR / "export/profile"
GRAPH_EXPORT_FOLDER = ROOT_DIR / "export/graph"
EXTRA_FEATURES_FOLDER = ROOT_DIR / "data/extra"

COLS_TO_KEEP = [
    "Title",
    "Subtitle",
    "Series",
    "Volume",
    "Author",
    "Author (Last, First)",
    "Publisher",
    "Date Published",
    "Year Published",
    "Genre",
    "Summary",
    "Number of Pages",
    "Audio Runtime",
    "Language",
    "ISBN",
    "Favorites",
    "Rating",
    "Physical Location",
    "Status",
    "Status Incompleted Reason",
    "Date Started",
    "Date Finished",
    "Date Added",
    "Tags",
    "Notes",
    "Google VolumeID",
    "Category",
    "Wish List",
    "Activities",
]


ENGLISH = """
a about above after again against all also am an and any are as at be because
been before being below between both but by can cannot could did do does doing
down during each few for from further had has have having he her here hers
herself him himself his how if in into is it its itself just me more most must
my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up upon
very was we were what when where which while who whom why will with would you
your yours yourself yourselves
"""

FRENCH = """
à afin ai ainsi alors après as au aucun aussi autre aux avaient avait avant
avec avez avoir avons ayant car ce cela ces cet cette ceux chaque chez comme
comment dans de depuis des deux donc dont du elle elles en encore entre es est
et étaient était étant été être eu eux fait faire font il ils je jusqu la là le
les leur leurs lorsque lui ma mais me même mes moi moins mon ne ni nos notre
nous on ont ou où par parce pas pendant peu peut plus pour pourquoi quand que
quel quelle quelles quels qui quoi sa sans se sera ses si sien soi soit sommes
son sont sous suis sur ta tandis te tes toi ton toujours tous tout toute toutes
très trop tu un une vers via voici voilà vont vos votre vous y
"""


def _strip_accents(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


STOP_WORDS_LIST = sorted({_strip_accents(w) for w in (ENGLISH + FRENCH).split()})
