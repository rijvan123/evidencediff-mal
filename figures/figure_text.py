# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Captions and description paragraphs for Figs. 1–6 (R10), with word-count checks:
# caption 70–350 words (target up to 150), description 60–120 words.
# Usage: python3 figure_text.py <out.json>
import json
import re
import sys

FIGS = [
    {
        "n": 1, "file": "Fig1_conceptual", "section": "Introduction (end); referred back to in Proposed framework, Conceptual model",
        "title": "Conceptual model of EvidenceDiff-Mal.",
        "caption": (
            "A malware incident on a Windows endpoint leaves evidence in three modalities: E1 host telemetry (event logs), "
            "E2 volatile memory and E3 static portable executable (PE) file features. Anti-forensic actions or collection "
            "failures remove or alter part of it; what survives is the observed evidence x_obs, with a gap/tamper mask m and "
            "a technique hypothesis c. EvidenceDiff-Mal draws K samples of the missing part, which become inferred evidence "
            "with conformal intervals and ledgered provenance; findings are recomputed and reported with their stability, "
            "or the method abstains. Blue solid boxes, observed (acquired) evidence; orange dashed, hatched boxes, inferred "
            "(reconstructed) evidence. ATT&CK, Adversarial Tactics, Techniques and Common Knowledge; TA0112, Defense "
            "Impairment tactic; TA0005, Stealth tactic; MCAR, MAR and MNAR, missing completely at random, at random and not "
            "at random; SHA-256, 256-bit Secure Hash Algorithm; α, miscoverage level."),
        "description": (
            "Figure 1 fixes the vocabulary used in the rest of the paper. The upper row, read from left to right, shows how "
            "evidence is produced and lost; the lower row, read from right to left, shows how EvidenceDiff-Mal turns the "
            "surviving evidence into findings. The two evidence styles carry one rule: anything drawn hatched is inferred and "
            "is never reported as acquired. The band at the bottom lists the requirements that apply at every step; they "
            "become design requirements DR1 (integrity and provenance), DR4 (uncertainty) and DR6 (privacy). The upper row "
            "frames objective O1, the reconstruction step O2 and the report O3."),
    },
    {
        "n": 2, "file": "Fig2_threat_model", "section": "Threat model and problem formulation",
        "title": "Threat model and trust boundaries.",
        "caption": (
            "Columns are the zones that evidence passes through, separated by trust boundaries TB1–TB4 (dashed lines). "
            "Adversaries A1–A4 (vermilion) act on the protected assets (pink) that their arrows reach; hazard H1 (dotted "
            "outline) is a failure of the method rather than an attacker. Controls (green) sit at the boundaries they "
            "protect. Blue box, acquired evidence; orange hatched box, derived (inferred) evidence. The bottom band groups "
            "the MITRE ATT&CK v20.1 techniques modelled in this study by their effect on evidence and names the modality "
            "affected (E1 host telemetry, E2 volatile memory, E3 static file features); timestomping (T1070.006) is "
            "simulated only. Event 1102, Security log cleared; 104, another event log cleared (recorded in the System log); "
            "4719, audit policy changed; Sysmon 16, Sysmon configuration changed. ATT&CK, Adversarial Tactics, Techniques "
            "and Common Knowledge; TA0112, Defense Impairment; TA0005, Stealth; PE, portable executable; SHA-256, 256-bit "
            "Secure Hash Algorithm; HMAC, hash-based message authentication code; MIA, membership-inference attack."),
        "description": (
            "Figure 2 states what EvidenceDiff-Mal defends and against whom. Read it from left to right along the evidence "
            "path and from top to bottom, from adversary to asset to control. The anti-forensic attacker A2 acts on the "
            "endpoint: it can clear or silence logs, delete or timestomp files, hide processes and pack binaries, and it can "
            "stop future forwarding, but it cannot alter copies already forwarded across TB1, the write-once store or the "
            "ledger. Eleven ATT&CK v20.1 technique identifiers are grouped by effect (destroy, suppress, hide, alter), and "
            "each maps to a mask operator in the evaluation. The figure underpins design requirements DR1, DR2 and DR6."),
    },
    {
        "n": 3, "file": "Fig3_taxonomy", "section": "Proposed framework — Technique and modality taxonomy",
        "title": "Technique and modality taxonomy of evidence reconstruction.",
        "caption": (
            "a, Six dimensions of the design space: missingness mechanism, ATT&CK v20.1 technique, evidence modality and "
            "artefact, reconstruction family, forensic use, and uncertainty and provenance support. Blue boxes with heavy "
            "outlines mark the choices made in EvidenceDiff-Mal, summarised as a path in the strip below. b, Capabilities of "
            "each reconstruction family as typically proposed (● yes, ○ partly, – no or not applicable); the highlighted row "
            "is the proposed framework. MCAR, MAR and MNAR, missing completely at random, at random and not at random; "
            "TA0112, Defense Impairment; TA0005, Stealth; PE, portable executable; GBDT, gradient-boosted decision trees; "
            "kNN, k-nearest neighbours; MICE, multivariate imputation by chained equations; ML, machine learning; GAIN, "
            "generative adversarial imputation nets; MIWAE and not-MIWAE, missing-data importance-weighted autoencoders "
            "(the latter for data missing not at random); CSDI, conditional score-based diffusion imputation; TabCSDI and "
            "TabDDPM, tabular diffusion models; EM, expectation–maximisation."),
        "description": (
            "Figure 3 places EvidenceDiff-Mal among existing ways of handling missing evidence. In panel a, read each column "
            "as one design choice; the highlighted boxes give the choice made here: technique-indexed MNAR loss from Defense "
            "Impairment and Stealth techniques, across all three modalities, reconstructed by mask- and technique-conditioned "
            "diffusion and reported with calibrated coverage and a ledger. Panel b compares the families on five "
            "capabilities. As typically proposed, none of the existing families combines technique-aware MNAR conditioning "
            "with calibrated coverage and provenance labels, which is the gap addressed by objectives O2 and O3. The "
            "reproduced methods are compared quantitatively in Table 4."),
    },
    {
        "n": 4, "file": "Fig4_architecture", "section": "Proposed framework — Architecture",
        "title": "Layered architecture of EvidenceDiff-Mal.",
        "caption": (
            "Five layers (L1–L5) process evidence from bottom to top; italic labels between layers name the artefacts passed "
            "across each interface, and grey text at the right of each layer gives the clauses of the standards it "
            "implements. The side planes list the standards (left) and the admissibility and privacy law (right) that "
            "constrain the design. Denoiser sizes are parameter counts in millions (M). Merkle batch roots carry timestamps "
            "signed locally; no external RFC 3161 time-stamping service is used. Blue, acquired (observed) evidence; orange "
            "hatched, derived (inferred) evidence. PE, portable executable; EMBER, Endgame Malware Benchmark for Research; "
            "SHA-256, 256-bit Secure Hash Algorithm; BSA, Bharatiya Sakshya Adhiniyam 2023; HMAC, hash-based message "
            "authentication code; GDPR, General Data Protection Regulation; DPDP, Digital Personal Data Protection; DDIM, "
            "denoising diffusion implicit model; S, sampling steps; K, samples per record; τ, abstention threshold; LR, "
            "logistic regression; MLP, multilayer perceptron; TreeSHAP, tree Shapley additive explanations; NIST, National "
            "Institute of Standards and Technology; CSF, Cybersecurity Framework; FRE, U.S. Federal Rule of Evidence."),
        "description": (
            "Figure 4 is the design blueprint. Read it from L1 at the bottom, where evidence is acquired and gaps or tampering "
            "are flagged, to L5 at the top, where findings are reported. L2 keeps acquired evidence in a write-once store and "
            "derived evidence in a separate, access-logged store, so inferred values cannot overwrite acquired ones (DR1). L3 "
            "pseudonymises user, host and IP fields before any model sees them (DR6). L4 holds the three denoisers (1.29, "
            "0.19 and 4.23 million parameters), the sampler, the conformal calibrator and the abstention rule (DR3, DR4), and "
            "L5 applies the same fixed detectors to every sample (DR5)."),
    },
    {
        "n": 5, "file": "Fig5_internal_working", "section": "Proposed framework — Internal working",
        "title": "Internal working of the diffusion and provenance engines.",
        "caption": (
            "a, Diffusion engine (one per modality). In training, observed cells are hidden at random and noised, and the "
            "denoiser ε_θ learns to predict the added noise from the noisy cells x_t, the noise level t, the remaining "
            "observed values x_obs, the mask m and the mask type c. In use, a denoising diffusion implicit model (DDIM) "
            "sampler runs S ≤ 50 reverse steps from Gaussian noise on the missing cells only, giving K = 10 samples per "
            "record (B, records per batch; d, features per record); a conformal step turns their spread into intervals or "
            "sets, and the reconstruction is accepted, labelled inferred, or withheld. b, Integrity and provenance engine. "
            "Each ledger entry is hashed together with the previous hash; batches are closed by a Merkle root signed locally "
            "(no external RFC 3161 service). Two tamper cases show where verification fails. Blue, observed; orange hatched, "
            "inferred; vermilion, tampering. MLP, multilayer perceptron; SHA-256, 256-bit Secure Hash Algorithm; ATT&CK, "
            "Adversarial Tactics, Techniques and Common Knowledge; θ, network weights; τ, width threshold."),
        "description": (
            "Figure 5 opens the two engines behind layers L4 and L2 of Fig. 4. In panel a, follow the top row for training and "
            "the lower row for reconstruction: observed cells are passed to the denoiser at every reverse step and copied "
            "unchanged into every sample, so the model fills gaps but never edits acquired values (DR3); the conformal step "
            "and the width test implement DR4. In panel b, read the ledger from left to right: because each entry includes "
            "the previous hash, editing an acquired item or relabelling inferred values as observed breaks verification from "
            "that entry onwards and changes the Merkle root (DR1). Algorithm 2 writes these entries."),
    },
    {
        "n": 6, "file": "Fig6_process_flow", "section": "Proposed framework — Process flow",
        "title": "Process flow of an investigation with EvidenceDiff-Mal.",
        "caption": (
            "Rectangles are steps and diamonds are decisions; grey text in each step gives the clause of the standard or law "
            "it implements. A digest mismatch sends evidence to quarantine and re-acquisition. When no gap or tamper is "
            "detected, reconstruction is skipped and only observed evidence is analysed. Reconstructions that are too "
            "uncertain are withheld and reported as not reconstructable, and unstable findings go to analyst review before "
            "anything is reported. The dashed blue loop is the drift monitor, which triggers retraining. The hatched step "
            "produces inferred evidence. K, samples per record; S, sampling steps; τ, uncertainty threshold; 27037 and "
            "27042, ISO/IEC 27037:2012 and ISO/IEC 27042:2015; 800-86, NIST Special Publication 800-86; ATT&CK, Adversarial "
            "Tactics, Techniques and Common Knowledge; CSF 2.0, NIST Cybersecurity Framework 2.0 (DE.AE, adverse event "
            "analysis; RS.AN, incident analysis; RS.CO, incident response reporting and communication); FRE, U.S. Federal "
            "Rule of Evidence; BSA, Bharatiya Sakshya Adhiniyam 2023; GDPR, General Data Protection Regulation; DPDP, "
            "Digital Personal Data Protection."),
        "description": (
            "Figure 6 gives the order in which the framework runs and every point at which it can stop. Read it down the "
            "central spine; each branch to the right is a safeguard that keeps an unreliable result out of the report. Four "
            "decisions control the flow: integrity of the acquired item, presence of a gap or tamper, width of the "
            "reconstruction intervals against τ, and stability of the finding at the conformal gate. Only evidence that "
            "passes all four contributes to an automated finding; the rest is quarantined, withheld or reviewed. The flow "
            "realises DR1, DR2, DR4 and DR5 and is the order followed by Algorithms 1 and 2."),
    },
]


def words(s):
    return len(re.findall(r"\S+", s))


ok = True
for f in FIGS:
    f["caption_full"] = f"Figure {f['n']}. {f['title']} {f['caption']}"
    f["caption_words"] = words(f["caption_full"])
    f["description_words"] = words(f["description"])
    c_ok = 70 <= f["caption_words"] <= 350
    d_ok = 60 <= f["description_words"] <= 120
    ok &= c_ok and d_ok
    note = "" if f["caption_words"] <= 150 else "  (above the 150-word target, within the 350-word limit)"
    print(f"Fig. {f['n']}: caption {f['caption_words']} words{note}; description {f['description_words']} words"
          f"{'' if c_ok and d_ok else '  <-- OUT OF RANGE'}")
open(sys.argv[1], "w").write(json.dumps(FIGS, indent=1, ensure_ascii=False))
sys.exit(0 if ok else 1)
