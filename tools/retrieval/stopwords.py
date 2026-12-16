"""Slovak function words shared by every place that keeps only content words."""
from __future__ import annotations

FUNCTION_WORDS = frozenset("""
a aj i alebo ci ze aby ked ak pretoze lebo tak takze teda ako akoby
v vo na o z zo s so k ku do od pre pri po za nad pod pred medzi cez u okolo podla kvoli voci
ja ty on ona ono my vy oni ony ma mi mna mne ta ti teba tebe ho mu ju jej jeho ich im nim nimi nich neho nej nu
si sa seba sebe svoj svoja svoje svojho svojej svoju svojom svojim svojich svojimi
to ten tento tato toto tieto tito tie tom tomto tej tejto tu tuto tych tychto tymi tymto tomu toho tohto
ktory ktora ktore ktori ktoreho ktorej ktoru ktorom ktorych ktorym ktorymi
aky aka ake aki akeho akej aku akom akych akym akymi
co coho comu com cim kto koho komu kom kym kolko kolkych kedy kde preco odkial
niekto nieco niecoho niecom niecim nejaky nejaka nejake nejaku nejakeho nejakej nejakom nejakych
kazdy kazda kazde kazdeho kazdej vsetko vsetci vsetky vsetkych vsetkym
je su som sme ste bol bola bolo boli byt bude budu by
mam mas mame maju mal mala mali
uz este tiez vsak vobec niekedy prave asi napr napriklad potom tam
""".split())

# Function words that are names too.
NAME_WORDS = frozenset("a o s k ku do ho ma to tom nad tej kazda lebo budu bolo mala".split())
NAME_STOP = FUNCTION_WORDS - NAME_WORDS

# Words that carry a condition of the question: never dropped by the shared list.
CONDITION_WORDS = frozenset("nie ne bez okrem ani iba len ale avsak nez".split())

# English function words of titles and keywords.
ENGLISH_FUNCTION_WORDS = frozenset("a an and based by for from in of on the to using with".split())

assert not FUNCTION_WORDS & CONDITION_WORDS and NAME_WORDS <= FUNCTION_WORDS
