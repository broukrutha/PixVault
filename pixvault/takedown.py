"""Removal requests that contain what each law or platform asks for.

These are drafts for the person to read, finish and send. They are not legal advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Route:
    key: str
    name: str
    use_when: str
    deadline: str
    after: str
    needs_intimate: bool = False


ROUTES = {
    r.key: r
    for r in (
        Route(
            "general", "Any platform", "The image breaks the platform's rules on impersonation or fake media.",
            "Set by each platform.",
            "Use the platform's own report form first and paste this text into it. Keep the reference number.",
        ),
        Route(
            "india", "India: IT Rules", "You are in India and the image is a morphed or fake image of you, impersonates you, or is intimate.",
            "2 hours for this kind of complaint, under the February 2026 amendment.",
            "Send it to the platform's Grievance Officer, listed on its website. You can also report at cybercrime.gov.in or call 1930.",
        ),
        Route(
            "us_intimate", "US: TAKE IT DOWN Act", "The image is intimate or sexual, real or AI-made, and you did not agree to it being posted.",
            "48 hours after a valid request, including known identical copies.",
            "Use the platform's TAKE IT DOWN request page. If it does not act in 48 hours, report it to the FTC at TakeItDown.ftc.gov.",
            needs_intimate=True,
        ),
        Route(
            "eu", "EU: Digital Services Act", "You are in the EU and believe the image is illegal, for example under privacy or data protection law.",
            "Without undue delay. The platform must confirm receipt and tell you its decision.",
            "Use the platform's illegal content form. If it refuses, you can complain inside the platform and to your national regulator.",
        ),
        Route(
            "copyright", "US: copyright (DMCA)", "You took the original photo yourself, and this is a copy or an edit of it.",
            "Expeditiously, once the notice is complete.",
            "Send it to the platform's designated copyright agent. Only use this if you own the photo: the statement is made under penalty of perjury.",
        ),
    )
}

LIMITS = {"name": 120, "email": 200, "platform": 80, "links": 4000, "original": 1000, "details": 3000}


class NoticeError(ValueError):
    def __init__(self, fields: dict[str, str]):
        super().__init__("Some details are missing.")
        self.fields = fields


@dataclass
class Notice:
    route: str
    name: str
    email: str
    platform: str
    links: list[str]
    details: str = ""
    original: str = ""
    representing: str = ""  # who the sender acts for, when it is not themselves
    confirmed: bool = False
    findings: list[str] = field(default_factory=list)


def _validate(n: Notice) -> None:
    errors = {}
    if n.route not in ROUTES:
        errors["route"] = "Choose which kind of request to write."
    if not n.name.strip():
        errors["name"] = "Enter your full name. It acts as your signature."
    if "@" not in n.email or n.email.strip() != n.email or " " in n.email:
        errors["email"] = "Enter an email address the platform can reply to."
    if not n.platform.strip():
        errors["platform"] = "Enter the site or app that is hosting the image."
    if not n.links:
        errors["links"] = "Add the exact link to each post or image."
    elif bad := [u for u in n.links if not u.startswith(("https://", "http://"))]:
        errors["links"] = f"Links must start with https:// ({bad[0][:60]})"
    if n.route == "copyright" and not n.original.strip():
        errors["original"] = "Say where the original is, or describe it (for example: a selfie I took in June 2025)."
    if not n.confirmed:
        errors["confirmed"] = "Confirm that this is true before creating the request."
    if errors:
        raise NoticeError(errors)


def write(n: Notice, today: str) -> dict:
    _validate(n)
    r = ROUTES[n.route]
    me = n.representing.strip()
    who = f"I am authorised to act for {me}, the person shown in the image." if me else "I am the person shown in the image."
    whose = "their" if me else "my"
    subject = {
        "general": "Report: fake or altered image of a real person",
        "india": "Grievance under Rule 3(2)(b), IT Rules 2021: morphed or impersonating image",
        "us_intimate": "Removal request under the TAKE IT DOWN Act (47 U.S.C. 223a)",
        "eu": "Notice of illegal content under Article 16, Regulation (EU) 2022/2065",
        "copyright": "Notice of claimed infringement, 17 U.S.C. 512(c)(3)",
    }[n.route]

    out = [f"To: {n.platform.strip()}", f"Date: {today}", f"Subject: {subject}", ""]
    if n.route == "copyright":
        out += [f"I am {'authorised to act for ' + me + ', ' if me else ''}the owner of the copyright in the original photograph."]
    else:
        out += [who]
    out += ["", "Where the image is:"] + [f"  {i}. {u}" for i, u in enumerate(n.links, 1)]
    if n.original.strip():
        out += ["", f"Original photo: {n.original.strip()}"]
    out += ["", {
        "general": f"The image is a fake or altered picture that uses {whose} likeness without consent. It breaks your rules on impersonation and manipulated media. Please remove it and any copies.",
        "india": f"The image is an artificially morphed image of {me or 'me'}, or impersonates {me or 'me'} in electronic form, and was published without consent. Please remove or disable access to it within the time set by Rule 3(2)(b), as amended in February 2026, and confirm in writing.",
        "us_intimate": "The image is an intimate visual depiction, or a digital forgery of one. I have a good faith belief that it was published without the consent of the person shown. Please remove it within 48 hours, and make reasonable efforts to remove known identical copies.",
        "eu": f"I consider this content illegal because it shows an altered image of {me or 'me'} without consent and processes {whose} personal data without a legal basis. Please remove it, confirm receipt, and tell me your decision and how to appeal it.",
        "copyright": "The material at the links above copies or alters that photograph without permission. Please remove it or disable access to it.",
    }[n.route]]
    if n.details.strip():
        out += ["", "More detail:", n.details.strip()]
    if n.findings:
        out += ["", "Technical comparison with the original (made with PixVault):"] + [f"  - {f}" for f in n.findings]
    out += ["", {
        "general": "The information in this report is accurate to the best of my knowledge.",
        "india": "The information in this complaint is true to the best of my knowledge.",
        "us_intimate": "The information in this request is accurate to the best of my knowledge.",
        "eu": "I have a bona fide belief that the information and allegations in this notice are accurate and complete.",
        "copyright": "I have a good faith belief that use of the material in this way is not authorised by the copyright owner, its agent, or the law. The information in this notice is accurate, and under penalty of perjury, I am the owner or am authorised to act for the owner of an exclusive right that is allegedly infringed.",
    }[n.route]]
    out += ["", f"Signed: {n.name.strip()}", f"Contact: {n.email}"]
    return {"subject": subject, "text": "\n".join(out), "deadline": r.deadline, "next": r.after}
