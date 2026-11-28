"""MedSentinel: an LLM-based early warning system for generic medicine shortages in England.

Weeks 1-2 scope:
  * collect_fda          - FDA warning letters (listing + full letter text)
  * collect_local        - EU/UK notices you saved by hand (PDF, HTML, TXT)
  * collect_concessions  - Community Pharmacy England price concession archive (ground truth)
  * labelling            - sample 100 documents and create the hand-labelling sheet
  * extract              - LLM extraction to structured JSON
  * score                - compare LLM extraction with your hand labels
"""

__version__ = "0.1.0"
