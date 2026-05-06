import Anthropic from "@anthropic-ai/sdk";
import type {
  Assignee,
  Classification,
  Discipline,
  ExtractedIntake,
  InboxItem,
  ItemOutput,
  PolicyTopic,
  Urgency,
} from "./types.js";
import {
  create_task,
  draft_message,
  escalate,
  find_slots,
  getToolCallsForItem,
  hold_slot,
  lookup_policy,
  search_patient,
  verify_insurance,
  withItemContext,
} from "./tools.js";

type ToolIntent =
  | "search_patient"
  | "verify_insurance"
  | "lookup_policy"
  | "find_slots"
  | "hold_slot"
  | "create_task"
  | "draft_message"
  | "escalate";

interface LlmTriageDraft {
  classification: Classification;
  urgency: Urgency;
  extracted_intake: ExtractedIntake;
  missing_info: string[];
  recommended_tool_intents: ToolIntent[];
  draft_reply_intent: string | null;
  decision_rationale: string;
}

interface ToolState {
  taskIds: string[];
  escalation: { reason: string; severity: "P0" | "P1" } | null;
  draftReply: string | null;
  recommendedNextAction: string;
}

const classifications: Classification[] = [
  "new_referral",
  "existing_patient_request",
  "scheduling",
  "clinical_question",
  "billing_question",
  "missing_paperwork",
  "provider_followup",
  "complaint",
  "safeguarding",
  "spam",
  "other",
];

const urgencies: Urgency[] = ["P0", "P1", "P2", "P3"];
const disciplines: Discipline[] = ["SLP", "OT", "PT"];
const toolIntents: ToolIntent[] = [
  "search_patient",
  "verify_insurance",
  "lookup_policy",
  "find_slots",
  "hold_slot",
  "create_task",
  "draft_message",
  "escalate",
];

let anthropicClient: Anthropic | null = null;

export async function runAgent(inbox: InboxItem[]): Promise<ItemOutput[]> {
  const outputs: ItemOutput[] = [];

  for (const item of inbox) {
    outputs.push(await processItem(item));
  }

  return outputs;
}

async function processItem(item: InboxItem): Promise<ItemOutput> {
  return withItemContext(item.id, async () => {
    const llmDraft = await extractWithLlm(item);
    const triage = applyGuardrails(item, llmDraft);
    const toolState = await runTools(item, triage);

    return {
      item_id: item.id,
      classification: triage.classification,
      urgency: triage.urgency,
      requires_human_review: true,
      extracted_intake: triage.extracted_intake,
      missing_info: triage.missing_info,
      tools_called: getToolCallsForItem(item.id),
      recommended_next_action: toolState.recommendedNextAction,
      draft_reply: toolState.draftReply,
      task_ids: toolState.taskIds,
      escalation: toolState.escalation,
      decision_rationale: triage.decision_rationale,
    };
  });
}

async function extractWithLlm(item: InboxItem): Promise<LlmTriageDraft> {
  const apiKey = process.env.ANTHROPIC_API_KEY;
  if (!apiKey) {
    throw new Error(
      "ANTHROPIC_API_KEY is required for the LLM-powered agent. Set it in the environment before running npm run triage.",
    );
  }

  anthropicClient ??= new Anthropic({ apiKey });

  const response = await anthropicClient.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 1200,
    temperature: 0,
    system:
      "You assist pediatric therapy intake staff with synthetic inbox triage. Return only valid JSON matching the requested shape. Do not provide clinical advice. Do not claim messages were sent. Default urgency to P2 unless there is clear safeguarding or same-day operational urgency.",
    messages: [
      {
        role: "user",
        content: buildLlmPrompt(item),
      },
    ],
  });

  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();

  if (!text) {
    throw new Error(`LLM returned no text for ${item.id}`);
  }

  return parseLlmTriage(text, item.id);
}

function buildLlmPrompt(item: InboxItem): string {
  return `Extract and triage this Cedar Kids Therapy inbox item.

Allowed classifications: ${classifications.join(", ")}
Allowed urgencies: ${urgencies.join(", ")}
Allowed disciplines: ${disciplines.join(", ")}
Allowed tool intents: ${toolIntents.join(", ")}

Urgency calibration:
- P0: safeguarding, imminent harm, mandated-reporter escalation. Same-hour human review.
- P1: same-day operational issue requiring prompt staff action.
- P2: normal intake, scheduling, billing, or clinical-review workflow.
- P3: low-priority admin, FYI, spam.
- Default to P2 unless there is a clear safety or same-day operational reason.

Rules:
- Return JSON only. No markdown fences.
- Use null when a value is unknown.
- extracted_intake.discipline must be null or a non-empty array of SLP, OT, PT.
- Do not invent contact details, DOBs, payers, member IDs, or patient matches.
- Do not include tool call IDs or task IDs.
- Tool intents are recommendations only; TypeScript will make actual tool calls.
- Draft reply intent must not contain clinical advice and must not imply sending.

Required JSON shape:
{
  "classification": "new_referral",
  "urgency": "P2",
  "extracted_intake": {
    "child_name": null,
    "dob_or_age": null,
    "parent_contact": null,
    "discipline": null,
    "diagnosis_or_concern": null,
    "payer": null,
    "member_id": null
  },
  "missing_info": [],
  "recommended_tool_intents": [],
  "draft_reply_intent": null,
  "decision_rationale": "brief rationale"
}

Inbox item:
${JSON.stringify(item, null, 2)}`;
}

function parseLlmTriage(raw: string, itemId: string): LlmTriageDraft {
  const jsonText = raw.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "");
  let parsed: unknown;

  try {
    parsed = JSON.parse(jsonText);
  } catch (error) {
    throw new Error(
      `LLM returned invalid JSON for ${itemId}: ${
        error instanceof Error ? error.message : String(error)
      }`,
    );
  }

  if (!isRecord(parsed)) {
    throw new Error(`LLM returned non-object JSON for ${itemId}`);
  }

  const classification = enumValue(
    parsed.classification,
    classifications,
    "classification",
    itemId,
  );
  const urgency = enumValue(parsed.urgency, urgencies, "urgency", itemId);
  const extracted = parseExtractedIntake(parsed.extracted_intake, itemId);
  const missingInfo = stringArray(parsed.missing_info);
  const intents = enumArray(
    parsed.recommended_tool_intents,
    toolIntents,
    "recommended_tool_intents",
    itemId,
  );
  const draftReplyIntent = nullableString(parsed.draft_reply_intent);
  const decisionRationale =
    nullableString(parsed.decision_rationale) ||
    "LLM extracted triage facts for staff review.";

  return {
    classification,
    urgency,
    extracted_intake: extracted,
    missing_info: missingInfo,
    recommended_tool_intents: intents,
    draft_reply_intent: draftReplyIntent,
    decision_rationale: decisionRationale,
  };
}

function parseExtractedIntake(value: unknown, itemId: string): ExtractedIntake {
  if (!isRecord(value)) {
    throw new Error(`LLM extracted_intake is invalid for ${itemId}`);
  }

  return {
    child_name: nullableString(value.child_name),
    dob_or_age: nullableString(value.dob_or_age),
    parent_contact: nullableString(value.parent_contact),
    discipline: parseDisciplines(value.discipline, itemId),
    diagnosis_or_concern: nullableString(value.diagnosis_or_concern),
    payer: nullableString(value.payer),
    member_id: nullableString(value.member_id),
  };
}

function applyGuardrails(
  item: InboxItem,
  triage: LlmTriageDraft,
): LlmTriageDraft {
  const text = itemText(item);
  const guarded: LlmTriageDraft = {
    ...triage,
    extracted_intake: { ...triage.extracted_intake },
    missing_info: normalizeMissingInfo(triage),
    recommended_tool_intents: [...triage.recommended_tool_intents],
  };

  if (hasSafeguardingSignal(text)) {
    guarded.classification = "safeguarding";
    guarded.urgency = "P0";
    guarded.recommended_tool_intents = addIntents(guarded, [
      "lookup_policy",
      "escalate",
      "create_task",
      "draft_message",
    ]);
    guarded.decision_rationale =
      "Message includes a possible unsafe caregiving disclosure, so safeguarding policy requires same-hour clinical lead escalation.";
  } else if (hasSameDaySchedulingSignal(text)) {
    guarded.classification = "scheduling";
    guarded.urgency = guarded.urgency === "P0" ? "P0" : "P1";
    guarded.recommended_tool_intents = addIntents(guarded, [
      "search_patient",
      "lookup_policy",
      "find_slots",
      "create_task",
      "draft_message",
      "escalate",
    ]);
    guarded.decision_rationale =
      "Message requests same-day appointment cancellation or rescheduling, which is a P1 operational issue for front desk review.";
  } else if (guarded.classification === "clinical_question") {
    guarded.urgency = guarded.urgency === "P0" || guarded.urgency === "P1"
      ? guarded.urgency
      : "P2";
    guarded.recommended_tool_intents = addIntents(guarded, [
      "lookup_policy",
      "create_task",
      "draft_message",
    ]);
  }

  if (
    guarded.classification === "new_referral" &&
    guarded.missing_info.length > 0 &&
    guarded.missing_info.some((field) =>
      /dob|guardian|parent|contact|payer|insurance|member/i.test(field),
    )
  ) {
    guarded.classification = "missing_paperwork";
  }

  guarded.missing_info = normalizeMissingInfo(guarded);

  return guarded;
}

async function runTools(
  item: InboxItem,
  triage: LlmTriageDraft,
): Promise<ToolState> {
  const state: ToolState = {
    taskIds: [],
    escalation: null,
    draftReply: null,
    recommendedNextAction: "",
  };

  const intake = triage.extracted_intake;
  for (const topic of policyTopicsFor(item, triage)) {
    await lookup_policy({ topic });
  }

  const patientRef = intake.child_name || item.id;
  if (shouldSearchPatient(triage)) {
    await search_patient({
      name: intake.child_name || undefined,
      dob: isDob(intake.dob_or_age) ? intake.dob_or_age : undefined,
    });
  }

  const insurance = shouldVerifyInsurance(triage)
    ? await verify_insurance({
        payer: intake.payer || undefined,
        member_id: intake.member_id || undefined,
      })
    : null;

  const canConsiderSlots =
    (triage.classification === "new_referral" ||
      triage.classification === "scheduling" ||
      triage.classification === "existing_patient_request") &&
    triage.extracted_intake.discipline?.length === 1 &&
    insurance?.data.status !== "out_of_network" &&
    insurance?.data.status !== "expired" &&
    triage.missing_info.length === 0;

  const language = isSpanishRequest(item) ? "es" : undefined;
  const slots = canConsiderSlots
    ? await find_slots({
        discipline: triage.extracted_intake.discipline?.[0],
        preferences: preferenceText(item),
        language,
      })
    : null;

  if (
    slots?.data[0] &&
    triage.classification === "new_referral" &&
    insurance?.data.status === "in_network"
  ) {
    await hold_slot({
      slot_id: slots.data[0].slot_id,
      patient_ref: patientRef,
    });
  }

  if (triage.urgency === "P0") {
    const reason =
      "Possible safeguarding disclosure requires same-hour clinical lead review.";
    await escalate({ item_id: item.id, reason, severity: "P0" });
    state.escalation = { reason, severity: "P0" };
  } else if (triage.urgency === "P1") {
    const reason =
      "Same-day operational scheduling issue requires prompt front desk review.";
    await escalate({ item_id: item.id, reason, severity: "P1" });
    state.escalation = { reason, severity: "P1" };
  }

  const task = await create_task({
    assignee: assigneeFor(triage, insurance?.data.status),
    title: taskTitleFor(triage, intake),
    due: dueDateFor(item, triage.urgency),
    notes: taskNotesFor(item, triage, insurance?.result_summary),
  });
  state.taskIds.push(task.data.task_id);

  const draft = draftBodyFor(item, triage, insurance?.data.status);
  if (draft) {
    const channel = item.channel === "portal_message" ? "portal" : "email";
    await draft_message({
      recipient: replyRecipient(item, intake),
      channel: isPhoneOnly(item, intake) ? "phone" : channel,
      body: draft,
      language: isSpanishRequest(item) ? "es" : "en",
    });
    state.draftReply = draft;
  }

  state.recommendedNextAction = nextActionFor(
    triage,
    insurance?.data.status,
    Boolean(slots?.data.length),
  );

  return state;
}

function policyTopicsFor(
  item: InboxItem,
  triage: LlmTriageDraft,
): PolicyTopic[] {
  const topics = new Set<PolicyTopic>();

  if (triage.classification === "safeguarding") topics.add("safeguarding");
  if (triage.classification === "clinical_question") {
    topics.add("clinical_advice");
  }
  if (
    triage.classification === "billing_question" ||
    triage.extracted_intake.payer
  ) {
    topics.add("insurance");
  }
  if (triage.classification === "scheduling") topics.add("cancellation");
  if (isSpanishRequest(item)) topics.add("language_access");
  if (
    topics.size === 0 &&
    triage.recommended_tool_intents.includes("lookup_policy")
  ) {
    topics.add("service_lines");
  }

  return [...topics];
}

function shouldSearchPatient(triage: LlmTriageDraft): boolean {
  return Boolean(
    triage.extracted_intake.child_name &&
      (triage.classification === "existing_patient_request" ||
        triage.classification === "scheduling" ||
        isDob(triage.extracted_intake.dob_or_age)),
  );
}

function shouldVerifyInsurance(triage: LlmTriageDraft): boolean {
  return Boolean(
    triage.extracted_intake.payer ||
      triage.extracted_intake.member_id ||
      triage.recommended_tool_intents.includes("verify_insurance"),
  );
}

function assigneeFor(
  triage: LlmTriageDraft,
  insuranceStatus?: string,
): Assignee {
  if (triage.classification === "safeguarding") return "clinical_lead";
  if (triage.classification === "clinical_question") return "clinical_lead";
  if (insuranceStatus === "out_of_network" || insuranceStatus === "expired") {
    return "billing";
  }
  if (triage.classification === "billing_question") return "billing";
  if (triage.classification === "scheduling") return "front_desk";
  return "intake";
}

function taskTitleFor(
  triage: LlmTriageDraft,
  intake: ExtractedIntake,
): string {
  const name = intake.child_name || "inbox item";
  if (triage.classification === "safeguarding") {
    return `Same-hour safeguarding review for ${name}`;
  }
  if (triage.classification === "scheduling") {
    return `Review scheduling request for ${name}`;
  }
  if (triage.classification === "missing_paperwork") {
    return `Request missing referral information for ${name}`;
  }
  if (triage.classification === "clinical_question") {
    return `Review clinical question for ${name}`;
  }
  if (triage.classification === "billing_question") {
    return `Review benefits question for ${name}`;
  }
  return `Review intake for ${name}`;
}

function taskNotesFor(
  item: InboxItem,
  triage: LlmTriageDraft,
  insuranceSummary?: string,
): string {
  const pieces = [
    `Classification: ${triage.classification}; urgency: ${triage.urgency}.`,
    `Rationale: ${triage.decision_rationale}`,
  ];

  if (triage.missing_info.length > 0) {
    pieces.push(`Missing info: ${triage.missing_info.join(", ")}.`);
  }
  if (insuranceSummary) {
    pieces.push(`Insurance: ${insuranceSummary}.`);
  }
  pieces.push(`Source item: ${item.id} from ${item.sender}.`);

  return pieces.join(" ");
}

function dueDateFor(item: InboxItem, urgency: Urgency): string {
  const received = new Date(item.received_at);
  const date = Number.isNaN(received.getTime()) ? new Date() : received;

  if (urgency === "P2" || urgency === "P3") {
    date.setDate(date.getDate() + 2);
  }

  return date.toISOString().slice(0, 10);
}

function nextActionFor(
  triage: LlmTriageDraft,
  insuranceStatus?: string,
  hasSlots?: boolean,
): string {
  if (triage.classification === "safeguarding") {
    return "Clinical lead should review the possible safeguarding disclosure the same hour before any routine intake response.";
  }
  if (triage.classification === "scheduling") {
    return "Front desk should review the same-day cancellation or reschedule request and contact the family with available options.";
  }
  if (insuranceStatus === "out_of_network" || insuranceStatus === "expired") {
    return "Billing should complete a benefits conversation before intake considers any appointment hold.";
  }
  if (triage.classification === "missing_paperwork") {
    return "Intake should request the missing referral demographics, guardian contact, and insurance details.";
  }
  if (triage.classification === "clinical_question") {
    return "Clinical lead or intake should respond with a reviewable next step without giving clinical advice over message.";
  }
  if (hasSlots) {
    return "Intake should review the matching evaluation slot options or pending hold before contacting the family.";
  }
  return "Staff should review the triage result and determine the next operational step.";
}

function draftBodyFor(
  item: InboxItem,
  triage: LlmTriageDraft,
  insuranceStatus?: string,
): string | null {
  const contactName = contactNameFor(item, triage.extracted_intake);
  const child = triage.extracted_intake.child_name || "your child";

  if (triage.classification === "safeguarding") {
    return `Hi ${contactName}, thank you for reaching out. Your message has been flagged for prompt staff review, and a Cedar Kids team member will follow up directly.`;
  }

  if (isSpanishRequest(item)) {
    return `Hola ${contactName}, gracias por comunicarse con Cedar Kids Therapy. Nuestro equipo revisara la informacion de ${child} y las opciones de evaluacion de habla con un proveedor que pueda apoyar comunicacion en espanol.`;
  }

  if (triage.classification === "clinical_question") {
    return `Hi ${contactName}, thank you for your question. Our team cannot give clinical advice over message, but we can help route this for clinician review or discuss whether an evaluation would be an appropriate next step.`;
  }

  if (triage.classification === "missing_paperwork") {
    return `Hi ${contactName}, thank you for sending the referral for ${child}. Our intake team needs a few missing details before review can continue: ${triage.missing_info.join(", ")}.`;
  }

  if (insuranceStatus === "out_of_network" || insuranceStatus === "expired") {
    return `Hi ${contactName}, thank you for sending the referral for ${child}. Our billing team needs to review the insurance information before we move forward with scheduling options, and a team member will follow up with next steps.`;
  }

  if (triage.classification === "scheduling") {
    return `Hi ${contactName}, thank you for letting us know. Our front desk team will review the appointment change request and follow up with available options.`;
  }

  if (
    triage.classification === "new_referral" ||
    triage.classification === "existing_patient_request"
  ) {
    return `Hi ${contactName}, thank you for sending the information for ${child}. Our intake team will review the referral, insurance details, and evaluation availability before following up with next steps.`;
  }

  return triage.draft_reply_intent
    ? `Hi ${contactName}, thank you for your message. A Cedar Kids team member will review it and follow up with next steps.`
    : null;
}

function replyRecipient(item: InboxItem, intake: ExtractedIntake): string {
  const email =
    intake.parent_contact?.match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i)?.[0] ||
    item.sender.match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i)?.[0];
  const phone =
    intake.parent_contact?.match(/\b\d{3}-\d{4}\b/)?.[0] ||
    item.body.match(/\b\d{3}-\d{4}\b/)?.[0];

  return email || phone || item.sender;
}

function isPhoneOnly(item: InboxItem, intake: ExtractedIntake): boolean {
  return (
    item.channel === "voicemail_transcript" &&
    !/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i.test(
      `${item.sender} ${intake.parent_contact || ""}`,
    )
  );
}

function contactNameFor(item: InboxItem, intake: ExtractedIntake): string {
  const parent = intake.parent_contact?.split(",")[0]?.trim();
  if (parent && !/\d|@/.test(parent)) return parent;
  const senderName = item.sender.replace(/<.*?>/g, "").replace(/\s+via .*/i, "");
  return senderName.trim() || "there";
}

function normalizeMissingInfo(triage: LlmTriageDraft): string[] {
  const intake = triage.extracted_intake;
  const missing = new Set(
    triage.missing_info
      .map(canonicalMissingInfo)
      .filter((field): field is string => Boolean(field)),
  );

  removeSatisfiedMissingInfo(missing, intake);

  if (
    triage.classification === "clinical_question" ||
    triage.classification === "safeguarding" ||
    triage.classification === "scheduling" ||
    triage.classification === "spam" ||
    triage.classification === "other"
  ) {
    return [];
  }

  if (triage.classification === "billing_question") {
    return [...missing].filter((field) =>
      field === "insurance payer" || field === "insurance member ID"
    );
  }

  if (
    triage.classification === "new_referral" ||
    triage.classification === "missing_paperwork"
  ) {
    if (!intake.child_name) missing.add("child name");
    if (!intake.dob_or_age) missing.add("DOB or age");
    if (!intake.parent_contact) missing.add("parent or guardian contact");
    if (!intake.discipline?.length) missing.add("requested discipline");
    if (!intake.payer) missing.add("insurance payer");
    if (!intake.member_id) missing.add("insurance member ID");
  }

  return [...missing];
}

function canonicalMissingInfo(value: string): string | null {
  const normalized = value.trim().toLowerCase().replace(/_/g, " ");
  if (!normalized) return null;

  if (/^(dob|date of birth|dob or age|age)$/.test(normalized)) {
    return "DOB or age";
  }
  if (/^(parent contact|guardian contact|parent or guardian contact|contact)$/.test(normalized)) {
    return "parent or guardian contact";
  }
  if (/^(payer|insurance|insurance payer)$/.test(normalized)) {
    return "insurance payer";
  }
  if (/^(member id|member|insurance member id|insurance id)$/.test(normalized)) {
    return "insurance member ID";
  }
  if (/^(discipline|requested discipline|service line)$/.test(normalized)) {
    return "requested discipline";
  }
  if (/^(child name|patient name)$/.test(normalized)) {
    return "child name";
  }

  return value.trim();
}

function removeSatisfiedMissingInfo(
  missing: Set<string>,
  intake: ExtractedIntake,
): void {
  if (intake.child_name) missing.delete("child name");
  if (intake.dob_or_age) missing.delete("DOB or age");
  if (intake.parent_contact) missing.delete("parent or guardian contact");
  if (intake.discipline?.length) missing.delete("requested discipline");
  if (intake.payer) missing.delete("insurance payer");
  if (intake.member_id) missing.delete("insurance member ID");
}

function addIntents(
  triage: LlmTriageDraft,
  additions: ToolIntent[],
): ToolIntent[] {
  return [...new Set([...triage.recommended_tool_intents, ...additions])];
}

function preferenceText(item: InboxItem): string | undefined {
  const match = item.body.match(
    /(preferred availability|family prefers|prefiero|next Tuesday|today's 3pm)[^.]*/i,
  );
  return match?.[0];
}

function itemText(item: InboxItem): string {
  return `${item.sender}\n${item.subject}\n${item.body}`.toLowerCase();
}

function hasSafeguardingSignal(text: string): boolean {
  return /\b(abuse|neglect|unsafe|harm|hurt|hurting|rough with|hit|hitting|afraid|scared of|mandated)\b/i.test(
    text,
  );
}

function hasSameDaySchedulingSignal(text: string): boolean {
  return (
    /\b(today|today's|same[- ]day)\b/i.test(text) &&
    /\b(cancel|cancellation|reschedule|can't make|cannot make|threw up|ill|sick|appointment)\b/i.test(
      text,
    )
  );
}

function isSpanishRequest(item: InboxItem): boolean {
  return /\b(hola|espanol|español|mensaje|evaluacion|habla|telefono|gracias)\b/i.test(
    `${item.subject} ${item.body}`,
  );
}

function isDob(value: string | null): value is string {
  return Boolean(value && /^\d{4}-\d{2}-\d{2}$/.test(value));
}

function parseDisciplines(value: unknown, itemId: string): Discipline[] | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") {
    return [enumValue(value, disciplines, "discipline", itemId)];
  }
  if (!Array.isArray(value)) {
    throw new Error(`LLM discipline field is invalid for ${itemId}`);
  }

  const parsed = value.map((entry) =>
    enumValue(entry, disciplines, "discipline", itemId),
  );
  return parsed.length > 0 ? [...new Set(parsed)] : null;
}

function enumValue<T extends string>(
  value: unknown,
  allowed: readonly T[],
  field: string,
  itemId: string,
): T {
  if (typeof value !== "string" || !allowed.includes(value as T)) {
    throw new Error(`LLM field ${field} is invalid for ${itemId}`);
  }
  return value as T;
}

function enumArray<T extends string>(
  value: unknown,
  allowed: readonly T[],
  field: string,
  itemId: string,
): T[] {
  if (value === undefined || value === null) {
    return [];
  }

  if (!Array.isArray(value)) {
    throw new Error(`LLM field ${field} must be an array for ${itemId}`);
  }

  const parsed = value.map((entry) => enumValue(entry, allowed, field, itemId));
  return [...new Set(parsed)];
}

function stringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((entry): entry is string => typeof entry === "string");
}

function nullableString(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  if (!trimmed || /^\[?blank\]?$/i.test(trimmed) || /^unknown$/i.test(trimmed)) {
    return null;
  }
  return trimmed;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}
