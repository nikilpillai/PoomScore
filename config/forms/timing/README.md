# Timing templates

Where each hold falls in the form, as a fraction of the performance (0 = first stop, 1 = last), taken from the
Mendeley reference performance of that form (scored with the leave-one-form-out stance ranges). Holds the
reference stop detector missed are interpolated between their neighbours (`measured: False`).

Used only for competition footage (`poomscore.worlds`), where one moving camera makes stance and facing weak
cues for matching stops to moves: a stop far from where that move usually falls costs extra in the aligner.
Not used when scoring the Mendeley performances themselves (that would be circular).
Example: the Taegeuk 8 slow uppercuts fall at 0.18 and 0.34 in the reference; at 0.17 and 0.34 for a 2026
Worlds Under 30 athlete.
