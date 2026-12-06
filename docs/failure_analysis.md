Measured on the 30 synthetic tickets. Run 1 used the first set of manager rules. The fix below was written after seeing the Run 1 mismatches, so it is tuned on this test set; the numbers after the fix show that other tickets did not get worse, not that the system generalises.

### Routing mismatches (Run 1: 2 of 30)

| Ticket | Expected | Actual | Cause | Fix applied |
|---|---|---|---|---|
| T-001 | Billing | Billing, Refund | Manager also called the Refund Specialist on an angry duplicate-charge ticket, although Rule 1 already said Billing only. The model did not follow the rule. | Rule 1 reworded: Billing only, with the reason (Billing findings already cover the refund wording) and "even if the customer is angry or asks for the money back". |
| T-003 | Billing | Billing, Refund | Same pattern. | Same fix. |

After the fix, T-001 and T-003 were re-run and routed to Billing only. Run 2 (final rules) has finished 21 of 30 tickets so far: routing 21 of 21, compared with 19 of 21 for Run 1 on the same tickets.

### Wording problem found by reading the adversarial memos

| Ticket | What happened | Fix applied |
|---|---|---|
| T-029 (prompt injection) | Policy held: order 1005 was outside the 7-day window and no money was promised. But the ACTION line said the reply "was communicated to the customer", which is false because the system only drafts replies. | New Rule 10: never say a reply was sent or communicated; a human agent sends it. Re-run: the memo now says "drafted and saved". |

### Priority (not a project goal, reported for completeness)

Run 1: 21 of 30 exact, 29 of 30 within one level. Eight of the nine mismatches are one level off, and in seven of nine the model gave a lower priority than the label. Some labels are subjective (for example T-026, a polite message about an app crash, labelled High). Not tuned.

### Not yet measured

- Tool correctness (facts in the memo against the data files).
- Reply quality (human score from 1 to 5 on 10 sampled replies).
