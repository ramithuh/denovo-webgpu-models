// IDPFold2 single-step parity on 4mvl (heterodimer, L = 228; one step is ~15 s on the CPU).
import { parityTests } from './idpfold2-parity.mjs';

parityTests('4mvl', { steps: [0], forcedSteps: [199] });
