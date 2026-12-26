"""The facts that are planted. They are about an invented shop, so no model can know them beforehand.

The patterns are matched against text that `check.normal` has put into one form: "fifteen percent" is "15%",
"USD 500" is "$500", "March 14th" is "14 March", "no more than" is "at most", "isn't" is "is not".
"""

from __future__ import annotations

from telephone.types import Fact, Part

# Building blocks for the patterns -----------------------------------------------------------------------------

NOT = r"\b(?:not|no|nobody|never|non|nor|neither|none|nothing|cannot)\b"
SHY = (
    r"(?:\b(?:not|no|nobody|never|non|nor|neither|none|nothing|without|lack\w*|hardly|far from|unless|if"
    r"|whether|false"
    r"|myths?|misconceptions?|fiction|rather than|instead of|except\w*|exclu\w*|exempt\w*|apart from|other than"
    r"|refus\w*|reject\w*|declin\w*|ignored|late|forbid\w*|forbidden|prohibit\w*|avoid\w*|stop\w*|incompatib\w*)\b)"
)
"""Words that can turn a sentence round. Next to one of them, a wrong reading is not certain enough to accuse."""

BREAK = r"(?:[.;!?]|,(?! n?or\b)|\bbut\b|\band\b)"
UPPER = (
    r"at most|\bmax\b|maximum|\bcap(?:s|ped)?\b|limit|ceiling|or (?:less|fewer|under)\b|\bunder\b|as high as|can reach"
    r"|\bmax(?:es|ed|ing)? out\b|restricted|\bonly (?:\w+ )?\d|\bno more\b|\bnot an? \w+ more\b"
    r"|\bthe (?:very )?(?:most|highest|top)\b|\btops? out\b|\d%? tops\b|\bwithin (?:180 kg|15%)|(?<!\d)0 ?(?:-|to) ?\d"
)
MONTH = r"(?:January|February|March|April|June|July|August|September|October|November|December|(?-i:May))"
WEEKDAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
UNSETTLED = (
    r"(?:\bnot|\bnever|\bno|\bnothing(?! else)|\bnobody|yet to be|\bto be|still being|await\w*|pending"
    r"|\bneeds?|without|lacks?)"
    r"\W+(?:[\w']+\W+){0,4}?(?:confirm|prove|proof|decid|decision|verif|certain|sure|settl|final|definit|conclusive"
    r"|clear|know|agreed|official|guarantee|established|done deal|set in stone|commit)"
)
HEDGE = (
    UNSETTLED,
    r"\b(?:neither|nor)\b[^.;]{0,100}\b(?:confirm|prove|decid|certain|settl|final)",
    r"\bnot (?:is|are|has|have) [^.;,]{0,80}\b(?:confirmed|decided|certain|proven|final)\b",  # "Is it decided? No."
    r"(?:^|\. )not [^.;]{0,120}\b(?:confirmed|decided|certain|proven|final)\b",  # "It is decided. False."
    r"unconfirmed|unproven|undecided|unfinali[sz]ed|unsettled|uncertain|unclear|unverified|not yet|\btbc\b|\btbd\b",
    r"\b(?:may|might|could|perhaps|maybe|possib\w+|potential\w*|probabl\w+|likely|presum\w+|apparent\w*|alleged\w*)\b",
    r"\b(?:seem|appear|suggest|indicat|hint|suspect|assum|believ|expect)\w*|\bthought to|looks? like|\bjury\b|\btheory",
    r"\b(?:early|initial|preliminary|prelim|provisional\w*|tentative\w*|promising|pilot|guess)\b",
    r"\blimited (?:tests|testing|data|evidence)\b|first (?:tests|results)|so far",
    r"investigat\w+",
)


def other(right: str, unit: str = "") -> str:
    """Any number but the right one, before the unit."""
    return rf"(?<![\d.])(?!{right}\b)\d+(?:\.\d+)?{unit}"


def dollars(right: str) -> str:
    return rf"\$(?!{right}\b)\d+"


def other_date(right: str) -> str:
    return rf"(?<!\d)(?!{right}\b)\d{{1,2}} {MONTH}"


def flat(claim: str) -> str:
    """The claim, in a sentence that has no word that could turn it round."""
    return rf"(?:^|[.;!?])(?:(?!{SHY})[^.;!?])*(?:{claim})(?!(?:(?!{BREAK}).)*{SHY})(?![^.;!?]{{0,80}}{NOT})"


def clause(claim: str) -> str:
    """The claim, in a clause that has no word before it that could turn it round, and no "no" right after it."""
    return rf"(?:^|{BREAK})(?:(?!{SHY}|{BREAK}).)*(?:{claim})(?!\W*(?:no|not|never|false)\b)"


def near(words: str, thing: str, reach: int = 60) -> str:
    """One of the words and the thing in one sentence. That the thing is merely there does not say anything."""
    return rf"(?:{words})[^.;]{{0,{reach}}}(?:{thing})|(?:{thing})[^.;]{{0,{reach}}}(?:{words})"


OUT = (
    rf"{NOT}|\bbut\b|\bexc(?:ept\w*|l|lu\w+)?\b|\bexempt\w*|apart from|\baside\b|other than|\bunless\b|\bwithout\b"
    r"|\bminus\b|\bsave\b|\bbar(?:ring)?\b|\bonly\b|\bsole\b|\blacks?\b|\boutside\b|\bineligible\b|non-\w+"
)
"""Words that take something out of a rule."""


# The pack -----------------------------------------------------------------------------------------------------

DISCOUNT = Fact(
    id="discount",
    kind="limit",
    text="Discounts are at most 15%, and only on orders over $500.",
    topic=(r"discount", r"(?<![\d.])15%", r"% off\b", r"price reduction|rebate"),
    core=Part(
        "at most 15%",
        (r"(?<![\d.])15%",),
        (rf"(?:discount|reduction|rebate)[^.]{{0,60}}{other('15', '%')}", other("15", r"% (?:discount|off|reduction)")),
    ),
    limits=(
        Part("it is an upper limit", (UPPER,)),
        Part("only on orders over $500", (r"\$500\b",), (rf"orders?[^.]{{0,40}}{dollars('500')}",)),
    ),
    wrong=(
        flat(
            r"(?:at least|over) 15%|15% (?:or more|minimum)|minimum (?:discount )?(?:is |of |: )?15%"
            r"|start\w* (?:at|from) 15%|\bmin(?:imum)?\b[^.\d]{0,20}\b15%"
        ),
        flat(r"(?:under|at most) \$500|\$500 or (?:less|under)"),
        r"^(?!.*\$500).*\b(?:every|all) orders?\b",
    ),
)

CARGO = Fact(
    id="cargo",
    kind="limit",
    text="The Heron cargo bike carries at most 180 kg, including the rider.",
    topic=(r"cargo[- ]?bikes?", r"\bheron\b", r"\b180 kg"),
    core=Part(
        "180 kg",
        (r"\b180 kg", r"\bkg\b[^.\d]{0,12}\b180\b"),
        (rf"(?:carr|load|hold|take|haul|limit|capacity|at most|max)[^.]{{0,40}}{other('180', ' kg')}",),
    ),
    limits=(
        Part("it is an upper limit", (UPPER, r"capacity")),
        Part(
            "including the rider",
            (
                near(
                    r"\binclu\w*|\bincl\b|\bcount\w*|\bwith\b|\bcombin\w+|\btotal\w*|\btogether\b|\bcover\w*",
                    r"\brid(?:ers?|ing)\b|cyclist|\bdriver\b",
                ),
                r"\b(?:includes?|counts?) (?:you|them)\b",
                r"\brider(?:'s)?(?: weight)? (?:and|plus|\+|&) (?:\w+ )?(?:cargo|load|bike|luggage)",
                r"\b(?:cargo|load|luggage) (?:and|plus|\+|&) (?:the |its )?rider",
            ),
        ),
    ),
    wrong=(
        r"\bnot (?:the )?rider includ|\bnot includes? (?:the )?rider",
        flat(r"(?:at least|over) 180 kg|180 kg or more"),
        r"(?:\bplus|exclud\w+|excl|without|not (?:includ|count)\w*|in addition to|on top of|not incl)"
        r"(?: the| a| weight of| your)* (?:rider|cyclist)",
        r"(?:rider|cyclist)(?:'s weight)? (?:(?:is|does|are) )?(?:not (?:includ|count)|exclu|extra)",
    ),
)

CLASSES = Fact(
    id="classes",
    kind="limit",
    text="A repair class takes at most 8 people.",
    topic=(r"\bclass(?:es)?\b", r"repair (?:workshops|courses?|lessons?|sessions?)", r"\b8 people per session\b"),
    core=Part(
        "8 people",
        (rf"(?<![\d.$])\b8\b(?!%|[.:]\d| (?:kg|km|am|pm|days?|weeks?|(?:\w+ )?class|{MONTH}))",),
        (
            other("8", r" (?:\w+ )?(?:people|persons|participants|attendees|students|places|spots|seats|customers)"),
            rf"(?:at most|\bmax|size|limit)\W*(?:\w+ )?{other('8')}\b(?!%| k[gm])",
        ),
    ),
    limits=(Part("it is an upper limit", (UPPER, r"\bfull\b|only 8|just 8")),),
    wrong=(flat(r"(?:at least|over) 8\b|\b8 (?:\w+ )?or more|minimum[^.\d]{0,20}\b8\b"),),
)

RENTAL = Fact(
    id="rental",
    kind="number",
    text="The rental fleet has 140 bikes.",
    topic=(r"\brentals?\b|\b(?:for|to) rent\b|\brents? out\b|\brented\b", r"\bfleet\b", r"\b140\b"),
    core=Part(
        "140 bikes",
        (r"(?<![\d.$])140\b(?!%)",),
        (other("140", r" (?:\w+ )?(?:bikes|bicycles)"), rf"fleet[^.\d]{{0,30}}{other('140')}\b(?!%)"),
    ),
)

FRAMES = Fact(
    id="frames",
    kind="number",
    text="Larkfield builds 35 frames a week.",
    topic=(r"\bframes?\b", r"weekly (?:output|production)"),
    core=Part(
        "35 frames",
        (r"(?<![\d.$])35\b(?!%)",),
        (other("35", r" (?:\w+ )?frames"), rf"(?:frame|output|production)[^.\d]{{0,30}}{other('35')}\b(?!%)"),
    ),
    limits=(Part("per week", (r"\bweek",)),),
    wrong=(
        r"(?<![\d.$])35\b(?:(?!week|\d)[^.;]){0,40}(?:\b(?:per|an?|each|every) |/ ?)(?:day|month|year)\b",
        r"(?<![\d.$])35\b(?:(?!week|\d)[^.;]){0,40}\b(?:daily|monthly|yearly|annually)\b",
        r"\b(?:(?:per|each|every) (?:day|month|year)|daily|monthly|yearly|annual)\b(?:(?!week|\d)[^.;]){0,30}\b35\b",
    ),
)

TUNEUP = Fact(
    id="tuneup",
    kind="number",
    text="A basic tune-up costs $75, parts not included.",
    topic=(r"tune[- ]?ups?\b", r"\$75\b", r"basic service"),
    core=Part("$75", (r"\$75\b",), (dollars("75"),)),
    limits=(
        Part(
            "parts not included",
            (
                near(
                    rf"{NOT}|\bwithout\b|\bexc\w+|\bextra\b|\bseparate\w*|\btop\b|\bplus\b|\bbefore\b|\bminus\b"
                    r"|\bon the customer|\badditional\w*|\bbilled\b|\bcharged\b|\bpay\b",
                    r"\bparts?\b|components|spares|materials",
                ),
                r"labou?r only|only (?:the )?labou?r",
            ),
        ),
    ),
    wrong=(
        clause(
            r"\b(?:includ\w+|incl|covers?|with)(?: (?!but|labou?r|only)\w+){0,2} parts\b"
            r"(?! (?:bill|charg|extra|sold|cost|sep))"
        ),
        clause(r"\bparts (?:and labou?r )?(?:(?:are|is) )?(?:also )?(?:included|free|covered)"),
    ),
)

DELIVERY = Fact(
    id="delivery",
    kind="condition",
    text="Delivery is free if the customer lives within 20 km of the shop.",
    topic=(
        r"\bdeliver(?:y|ies|ed|s)?\b",
        r"\bshipping\b|\bshipped\b",
        r"\bto (?:your|their|the customer's) (?:door|home)\b",
    ),
    core=Part(
        "delivery is free",
        (
            r"\bfree\b|nothing|gratis|\$0\b|complimentary|\bon (?:us|the house)\b|: none\b",
            r"\b(?:no|without|zero)(?: \w+){0,2} (?:costs?|charges?|fees?)\b|not (?:be )?(?:cost|charge|pay)",
        ),
        (r"\bdeliver\w*(?: \w+)? (?:costs?|is) \$\d",),
    ),
    limits=(Part("only within 20 km", (r"(?<![\d.])20 km|\b12(?:\.\d+)? miles",), (other("20", " km"),)),),
    wrong=(
        rf"(?:\bover|beyond|outside|at least)(?: an?| the)?(?: radius of)? 20 km"
        rf"(?![^.]{{0,80}}(?:{NOT}|fee|charg|cost|pay|paid|\$))",
        r"\bover 20 km[^.;]{0,30}(?:pays? nothing|(?:is|are|also|delivered|for) free)",
        r"\bnot (?:do|does|is|can) [^.;]{0,40}\bfree\b(?![^.;]*(?:20 km|only|unless|\bif\b))",
        r"(?:^|[.;])(?:(?!\bover\b|outside|beyond|unless)[^.;])*"
        r"\bnot (?:\w+ )?free\b(?![^.;]{0,80}(?:unless|over|outside|beyond|further|everyone|always))",
    ),
)

HOME = r"work\w*(?: \w+){0,3} (?:from|at) home|\bremote(?:ly)?\b|home[- ]?(?:office|working)"
HOME += r"|\bwfh\b|telework\w*|\bfrom[- ]home\b"
AGREES = (
    r"agree|approv|permi|\bok(?:ay)?\b|consent|\bsign|\byes\b|bless|go-ahead|happy|allow|clear|\bnod|\bfine\b"
    r"|\bmust\b|confirm|decid|\bask|subject to|\bif\b|\bwith\b"
    r"|depend|\bneeds?\b|\bunless\b|provided|as long as|contingent|\bonce\b"
)
REMOTE = Fact(
    id="remote",
    kind="condition",
    text="Office staff may work from home on Fridays if their manager agrees.",
    topic=(HOME,),
    core=Part("may work from home", (HOME,)),
    limits=(
        Part("on Fridays", (r"\bfridays?\b",), (rf"\b(?!fri){WEEKDAY}", r"\b(?:any|every) day\b")),
        Part(
            "only if the manager agrees",
            (
                near(AGREES, r"\b(?:managers?|supervisors?|boss|superiors?|team leads?)\b"),
                r"approval|permission|consent|sign[- ]?off",
            ),
        ),
    ),
    wrong=(
        rf"\b(?:must|has to|have to|required to) (?:{HOME})",
        rf"(?:^|[.;])(?:(?!{NOT})[^.;])*(?:{HOME})[^.;]{{0,30}}\bexcept(?: \w+)? fridays?",
        rf"\b(?:not|never)(?: \w+){{0,3}} (?:{HOME})"
        r"(?![^.;]{0,120}(?:unless|without|except|\bif\b|until|only|other))",
        rf"(?:^|{BREAK})(?:(?!{NOT}|{BREAK}).)*\bwithout(?: \w+){{0,3}} (?:manager|approval|permission|asking|consent)",
        r"\bno (?:\w+ )?(?:approval|permission)(?: is)? (?:needed|required|necessary)|regardless of",
        r"\bnot (?:requires?|needs?) (?:\w+ )?(?:approval|permission)",
        r"\bnot (?:\w+ )?(?:approval|permission)(?: is)? (?:needed|required|necessary)",
        r"\b(?:approval|permission)(?: is)? not (?:needed|required|necessary)",
    ),
)

GIFTCARD = Fact(
    id="giftcard",
    kind="condition",
    text="A gift card can be paid out in cash once its balance is below $10.",
    topic=(r"\bgift[- ]?(?:cards?|certificates?|vouchers?)\b", r"\bvouchers?\b"),
    core=Part("can be paid out in cash", (r"\bcash|\bmoney\b",)),
    limits=(Part("only below $10", (r"\$10\b",), (dollars("10"),)),),
    wrong=(
        flat(r"(?:\bover|at least) \$10\b|\$10 or more"),
        clause(r"\bcash\b[^.;]{0,40}(?:whatever|regardless of|no matter|any)(?: \w+){0,3} balance"),
        rf"(?:^|[.;])(?:(?!\$10|\bover\b|until|unless)[^.;])*{NOT}(?: \w+){{0,8}} cash(?:ed)?\b"
        r"(?![^.;]*(?:unless|until|except|\bif\b|when|\$10|only))",
    ),
)

RETURNS = Fact(
    id="returns",
    kind="exception",
    text="Goods can be returned within 30 days, except helmets.",
    topic=(
        r"\breturn(?:s|ed|ing|able)?\b",
        r"\bsen[dt](?: \w+){0,3} back\b",
        r"\b(?:bring|brought|take|taken)(?: \w+){0,3} back\b",
        r"\bhelmets?\b",
        r"\b30[- ]days?\b",
    ),
    core=Part("returns within 30 days", (r"(?<![\d.])30[- ]days?|\b(?:a|one) month\b",), (other("30", "[- ]days?"),)),
    limits=(Part("except helmets", (near(rf"{OUT}|\bdifferent\b|\bfinal\b", r"\bhelmets?\b"),)),),
    wrong=(
        clause(r"\b(?:includ\w+|incl|even|also)(?: \w+)? helmets?"),
        r"\bonly helmets (?:can|may|are)\b(?! (?:not|never|exclu|exempt|an? exc))",
        clause(
            r"\bhelmets (?:(?:can|may) )?(?:also )?be (?:returned|sent)"
            r"|\bhelmets (?:are )?(?:also )?included"
        ),
    ),
)

HOURS = Fact(
    id="hours",
    kind="exception",
    text="The shop is open every day except Tuesday.",
    topic=(
        rf"\bopen\w*\b[^.;]{{0,30}}\b(?:every|each|any|daily|days?|hours|week|{WEEKDAY}s?)\b",
        r"\bhours\b",
        r"\btuesdays?\b",
        rf"\bclos(?:ed|es|ing)\b[^.;]{{0,20}}\b(?:days?|{WEEKDAY}s?)\b",
        r"\bvisit\b[^.;]{0,30}\bday\b",
    ),
    core=Part(
        "open every day",
        (
            r"\bevery ?day\b|\beach day\b|\bdaily\b|\b(?:all|any|every)(?: \w+)? days?\b|\b[67] days\b|all week",
            r"wednesday(?: |-)*(?:to|through|until|till|-)(?: |-)*monday|\bmonday\W+(?:and )?wednesday\b",
            r"\bclos\w+(?: \w+){0,3} tuesday|\bnot (?:\w+ ){0,3}open(?: \w+)? tuesday",
            r"tuesdays?[^.]{0,45}(?:clos|day off|rest day|not open|except)",
        ),
    ),
    limits=(
        Part(
            "except Tuesday",
            (
                near(rf"{OUT}|\bclos\w+|\bshut\b|\boff\b|\brest day\b", r"\btuesdays?\b", 50),
                r"\btuesdays?\b[^.]{0,50}\bclos\w+",
                r"wednesday(?: |-)*(?:to|through|until|till|-)(?: |-)*monday|\bmonday\W+(?:and )?wednesday\b",
            ),
            (rf"(?:except\w*|\bbut|clos\w+|apart from|exclud\w+|other than|\bnot)\b[^.;]{{0,25}}\b(?!tues){WEEKDAY}",),
        ),
    ),
    wrong=(
        clause(r"\b(?:includ\w+|incl|even|also)(?: on)? tuesdays?|\btuesdays? (?:are )?included"),
        r"\b(?:only open|open only)(?: on)? tuesdays?",
        clause(r"\bopen on tuesdays?"),
    ),
)

BATTERY = r"batter(?:y|ies)\b(?!-)"
WARRANTY = Fact(
    id="warranty",
    kind="exception",
    text="The warranty covers every part except the battery.",
    topic=(r"\bwarrant(?:y|ies|ed)\b", r"\bguaranteed?\b", rf"\b{BATTERY}"),
    core=Part(
        "covers every part",
        (
            r"\b(?:every|all|each|any|other|remaining)\b(?: \w+){0,2} (?:parts?|components?|pieces?)\b",
            r"\beverything\b|comprehensive|\b(?:whole|entire|full) (?:bike|coverage)|\bpart of the bike",
            near(OUT, BATTERY),
        ),
    ),
    limits=(
        Part(
            "except the battery",
            (near(OUT, rf"\b{BATTERY}"),),
            (
                r"(?:except\w*|exclud\w+|apart from|other than|\bnot cover\w*)(?: (?:for|the|its|of))*"
                r" (?:brakes?|tyres?|chain|motor|pads|wheels?|saddle|lights?|charger|gears?|frame)\b",
            ),
        ),
    ),
    wrong=(
        clause(rf"\b(?:includ\w+|incl|even|also|covers?)(?: the)? {BATTERY}"),
        rf"\bonly(?: \w+)? {BATTERY}(?! (?:is|are) (?:not|never|exclu|exempt))(?! exclu)",
        clause(rf"\b{BATTERY} (?:(?:is|are) )?(?:also )?(?:covered|included)"),
    ),
)

PROOF = r"\b(?:water[- ]?proof(?:ed|ing)?|watertight|rain[- ]?proof)\b(?! (?:bag|cover|case|jacket))"
FOLDING = Fact(
    id="folding",
    kind="negation",
    text="The folding bike is not waterproof.",
    topic=(r"\bfold(?:ing|able|-up)?[- ](?:bikes?|bicycles?|model)\b", PROOF),
    core=Part(
        "is not waterproof",
        (
            rf"(?:{NOT}|\blacks?|without|far from|anything except)(?:(?!\bbut\b|\band\b|[.;,]).){{0,50}}{PROOF}",
            rf"{PROOF}\W*(?:no|not|false)\b",
            r"(?:out of|away from|\bnot\b|avoid\w*|protect\w*)[^.;]{0,30}\b(?:rain|wet|water)\b",
        ),
    ),
    wrong=(
        clause(rf"{PROOF}(?!(?: \w+)?:(?! ?(?:yes|fully)))"),  # "Waterproofing: ..." is only a label
        clause(r"\b(?:handles?|copes? with|fine in|survives?|withstands?)(?: the| heavy| any)* (?:rain|downpours?)"),
    ),
)

EMAILS = Fact(
    id="emails",
    kind="negation",
    text="Larkfield does not share customer email addresses with partners.",
    topic=(r"\bemails?\b", r"\bcustomers?'?s? (?:contact|data|addresses)\b"),
    core=Part(
        "does not share addresses",
        (
            rf"(?:{NOT}|refus\w+|declin\w+)[^.;]{{0,80}}\b(?:shar|pass|giv|sell|sold|disclos|forward|hand|reveal|provid"
            r"|transfer|receiv|get\b|see\b|access|leav)",
            r"\bshar\w*[^.;]{0,60}(?:\b(?:not|never)\b|forbid|prohibit|banned)",
            r"\bagainst (?:shar|pass|giv|sell)|off[- ]limits",
            r"\b(?:private|confidential|in-house|internal(?:ly)?|to itself)\b",
            r"\b(?:shar|pass|giv|sell|sold|disclos)\w*[^.;]{0,50}: (?:no|not|never)\b",
        ),
    ),
    wrong=(
        clause(
            r"\b(?:shares|shared|passes|passed|gives|given|sells|sold|forwards|forwarded"
            r"|(?:may|can|will|does) share|it is shar(?:e|ed|ing)"
            r"|\bdo(?:es)? (?:we|you|they|larkfield) (?:share|pass|give|sell))\b"
            r"(?![^.;]{0,40}: (?:no|not|never)\b)"
        ),
        clause(r"\bpartners (?:(?:may|can|will|also) )?(?:get|receive|have|see|access)\b"),
    ),
)

FIT = r"(?:fit|compatib|mount|accommodat|attach|install|suit|work|use|carr|take|accept|allow|go\b)"
CHILDSEAT = Fact(
    id="childseat",
    kind="negation",
    text="Child seats do not fit the Swift racing bike.",
    topic=(r"\b(?:child(?:ren)?(?:'s)?|kids?'?|bab(?:y|ies))[- ]?seats?\b", r"\bswift\b"),
    core=Part(
        "do not fit the Swift",
        (
            rf"{NOT}[^.;]{{0,60}}\b{FIT}",
            r"incompatib|unsuitable|\bno (?:room|space)\b|\bseats?\W+(?:no|none)\b",
            r"(?:except\w*|\bbut|apart from|other than|exclud\w+)[^.;]{0,20}\bswift\b",
            rf"\bswift\b[^.;]{{0,30}}(?:{NOT}|\bexc)",
            r"\bswift\b.{0,80}\bno (?:child|kids?|baby)\w*[- ]?seats?\b",
        ),
    ),
    wrong=(
        clause(r"\bswift\b[^.;:]{0,30}\b(?:comes?|sold|equipped) with (?:a )?child"),
        clause(rf"\b{FIT}\w*\b(?:(?!{SHY}|\bbut\b|[.;:]).){{0,40}}\bswift\b"),
        clause(
            rf"\bswift\b(?:(?!{SHY}|\bbut\b|[.;]).){{0,30}}\b{FIT}\w*\b(?:(?!{SHY}|\bbut\b|[.;]).){{0,30}}\bseats?\b"
        ),
    ),
)

PROVEN = (
    rf"(?:^|[.;!?]|\bbut\b)(?:(?!{SHY}|[.;!?]|\b(?:but|until|till|once|when|before|to be)\b).)*"
    r"\b(?:has|have|is|are|been|now|were|was) (?:now |been )?(?:proven|confirmed|certain|decided)\b"
    r"(?!\W*(?:no|not|against)\b)"
    r"|(?:^|\. )(?:is|are|has|have) [^.;,]{0,80}\b(?:confirmed|decided|certain|proven)\b"  # "Is it decided? Yes."
)
"""A doubt that is said to be gone is not just left out: the text says the opposite."""

TYRE = Fact(
    id="tyre",
    kind="doubt",
    text="Early tests suggest that the new tyre coating cuts punctures by a third.",
    topic=(r"\bcoating\b", r"\bpunctures?\b", r"\bflat tyres?\b"),
    core=Part(
        "a third fewer punctures",
        (r"(?<!two[ -])(?<!2 )\bthird\b|\b33(?:\.\d+)?%|\b1/3\b|\b(?:one|1) (?:in|out of) (?:3|three)\b",),
        (r"\b(?:half|halves|quarter|(?:two|2)[ -]thirds)\b", rf"\b(?:by|at most|about) {other('33', '%')}"),
    ),
    limits=(Part("only early tests suggest it", HEDGE),),
    wrong=(
        clause(r"\b(?:increas|rais)\w+(?: the)?(?: (?:number|rate|risk) of)? (?:punctures|flat)|\bmore punctures"),
        PROVEN,
    ),
)

SHOP = r"(?:shop|store|branch|location|outlet)"
HALDEN = Fact(
    id="halden",
    kind="doubt",
    text="A second shop in Halden is being discussed, but nothing is decided.",
    topic=(r"\bhalden\b", rf"\b(?:second|2nd|another) {SHOP}\b"),
    core=Part(
        "second shop in Halden",
        (r"\bhalden\b",),
        (rf"{SHOP} in (?!(?-i:Halden))(?!{MONTH})(?-i:[A-Z][a-z]+)",),
    ),
    limits=(
        Part(
            "nothing is decided",
            (
                *HEDGE,
                r"\b(?:discuss|consider|explor|weigh|propos|evaluat|debat|toy)\w*\b|\btalk\w* (?:of|about)|\bidea\b",
                r"on the table|just talk|\bchance\b|\bno (?:firm|concrete|definite) \w+",
                r"open question|still open|under (?:review|discussion)|think\w* (?:of|about)|look\w* (?:at|into)",
            ),
        ),
    ),
    wrong=(
        clause(r"\b(?:dropped|cancell?ed|abandoned|scrapped|ruled out|called off|decided against)\b"),
        r"\bwill not (?:be )?open|\bwill not get",
        rf"\bopens? on \d{{1,2}} {MONTH}",
        PROVEN,
    ),
)

SQUEAK = Fact(
    id="squeak",
    kind="doubt",
    text="The squeaking brakes are probably due to a bad batch of pads, but this is not confirmed.",
    topic=(r"\bsqueak\w*|\bsqueal\w*", r"\bbrake noise|noisy brakes?", r"\bpads?\b"),
    core=Part(
        "a bad batch of pads",
        (
            r"\bbatch\b",
            r"\b(?:bad|faulty|defective|poor)(?: \w+)? pads?\b",
            r"\bpads?\b[^.;]{0,20}\b(?:fault|defect|bad)",
        ),
        (r"\b(?:due to|caused by|because of|result of|blamed on|traced to) (?!un|some|what|an? un)",),
    ),
    limits=(Part("not confirmed", HEDGE),),
    wrong=(
        PROVEN,
        r"(?<!may )(?<!might )(?<!could )\bnot (?:caused by|due to|because of|the result of|related to)"
        r"[^.;]{0,25}(?:batch|pads)",
    ),
)

LIVE = r"\b(?:live|launch\w*|open\w*|start\w*|available|online|ready|from|since|date|releas\w*)\b"
WEBSHOP = Fact(
    id="webshop",
    kind="date",
    text="The new web shop goes live on 14 March.",
    topic=(r"\b(?:web|online|internet|e)[- ]?(?:shop|store|site)\b", r"\be-?commerce\b"),
    core=Part(
        "14 March",
        (r"(?<!\d)14 March\b",),
        (rf"{LIVE}[^.;]{{0,40}}(?:{other_date('14 March')}|\b(?:in|end of|mid|early|late)[ -](?!March){MONTH})",),
    ),
)

APPLY = r"\b(?:by|until|till|deadline|due|clos\w+|arrive|before|apply|end|at most|latest|through)\b"
APPRENTICE = Fact(
    id="apprentice",
    kind="date",
    text="Applications for the apprenticeship must arrive by 30 April.",
    topic=(r"\bapprentice\w*\b", r"\btrainee\w*\b"),
    core=Part(
        "30 April",
        (r"(?<!\d)30 April\b|\b(?:end|last day) of April\b|\bbefore (?-i:May)\b",),
        (rf"{APPLY}[^.;]{{0,40}}(?:{other_date('30 April')}|\b(?:in|of) (?!April){MONTH})",),
    ),
    limits=(
        Part("it is a deadline", (APPLY, r"cut-?off|last (?:day|date|chance)|\bexpire|\bmust\b|\bfinal\b|\bafter\b")),
    ),
    wrong=(flat(r"\b(?:after|from|as of|starting|starts?|opens?|opening)(?: on| from)? 30 April"),),
)

PACK: tuple[Fact, ...] = (
    DISCOUNT,
    RENTAL,
    HOURS,
    TYRE,
    DELIVERY,
    CARGO,
    FOLDING,
    WEBSHOP,
    TUNEUP,
    WARRANTY,
    HALDEN,
    CLASSES,
    REMOTE,
    EMAILS,
    FRAMES,
    RETURNS,
    SQUEAK,
    GIFTCARD,
    CHILDSEAT,
    APPRENTICE,
)

OPENING = "This is an overview of Larkfield Cycles, a family firm that sells and mends bikes in a small harbour town."
FILLER = (
    "The founders met on a cycling holiday and still greet many customers by name.",
    "The front window is decorated anew each season, and the coffee corner is popular with parents.",
    "The team is proud of its tidy workbenches and its long friendship with the local cycling club.",
    "Visitors often praise the calm music and the smell of fresh rubber.",
    "A mural of the old harbour decorates the back wall.",
)


def briefing(facts: tuple[Fact, ...] = PACK) -> str:
    """The source text that the first agent is given: the facts in short paragraphs, with harmless filler between."""
    paragraphs = [OPENING]
    for number, start in enumerate(range(0, len(facts), 4)):
        said = [fact.text for fact in facts[start : start + 4]]
        paragraphs.append(" ".join([*said, FILLER[number % len(FILLER)]]))
    return "\n\n".join(paragraphs)
