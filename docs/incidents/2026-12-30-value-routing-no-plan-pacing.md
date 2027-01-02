# 2026-12-30 — Value routing without inferred subscription balances

## Decision

Provider plan multipliers and gateway-estimated 5-hour, weekly, and monthly
spend were removed from route scoring. Those estimates could not represent
provider-side quota accurately and could hide usable quota behind guessed
windows. The MiniMax balance poll was removed for the same reason.

Eligible routes now use published model input/output prices, the observed
prompt/completion mix, model capability priors, measured route quality, and
latency. Value has the largest score weight. Unknown prices receive no value
credit. The named Luna, DeepSeek 4.1, and Muse Ember routes are not special
cased: catalog prices and capability evidence decide their relative value.

Provider 429 responses remain the availability signal. The cooldown system
continues to suppress a provider or route while upstream errors indicate
quota exhaustion, and normal provider health and privacy eligibility filters
remain in force. Provider policy config is limited to privacy metadata such
as `trains_on_data`; it does not influence cost or quota ranking.
