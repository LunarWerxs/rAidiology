---
license: other
license_name: other
license_link: LICENSE
tags:
  - medical-imaging
  - not-a-medical-device
extra_gated_heading: "Proprietary model - commercial subscription required"
extra_gated_description: "{{GATE_NOTE}}"
extra_gated_prompt: |-
  This model is proprietary software under the rAidiology Software License Agreement (All Rights Reserved) and Commercial License (COMMERCIAL-LICENSE.md).

  1. Paid subscription required. Free downloads are not available. All use of the seven rAidiology AI models requires an active recurring subscription: https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md
  2. No redistribution or distillation. You may not redistribute, resell, extract weights, or use model outputs or weights to train or distill competing models.
  3. Not a medical device. The model is not cleared or approved by the FDA or any other regulator and may not be used for clinical diagnosis, treatment, or patient-care decisions.
  4. No re-identification. You will not use the model or its outputs to try to identify any individual.
  5. Contact. For institutional pilots, PO/invoice billing, or Enterprise/OEM licensing, email contact@lunarwerx.com.
extra_gated_fields:
  Name: text
  Affiliation: text
  Country: country
  Organisation type:
    type: select
    options:
      - University or school
      - Public research body
      - Public hospital or health body
      - Charity
      - Government
      - Company
      - Individual
  Intended use:
    type: select
    options:
      - Research
      - Education
      - Personal
      - Other
  I have read the rAidiology Software License in the LICENSE file of this repository: checkbox
  I have an active paid subscription from LunarWerx, or I am asking about one: checkbox
  I understand this model is not a medical device and I will not use it for diagnosis or treatment: checkbox
  I will not use this model or its outputs to try to identify any person: checkbox
  I understand that every use of this model needs an active paid subscription from LunarWerx: checkbox
extra_gated_button_content: "I agree and ask for access"
---

{{CARD}}
