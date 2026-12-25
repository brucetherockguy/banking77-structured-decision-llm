"""Deterministic offline benchmarks for Banking Agent Tool Selection (240 items) and RAG Sufficiency (240 items)."""
from pathlib import Path
import hashlib, json, random
from .config_s4 import INPUTS, require, write

AGENT_TOOLS = [
    ('00', 'freeze_physical_card', 'Freeze a lost, stolen, or compromised physical card. Required arg: card_last4 (4 digits).'),
    ('01', 'order_replacement_card', 'Order a replacement physical card to an address. Required args: card_last4 (4 digits), city.'),
    ('02', 'track_card_delivery', 'Track courier status of a dispatched card order. Required arg: order_id (ORD-xxxx).'),
    ('03', 'check_transfer_status', 'Look up status of a pending or failed transfer. Required arg: transfer_ref (TRF-xxxx).'),
    ('04', 'cancel_scheduled_transfer', 'Cancel a scheduled or pending outgoing transfer. Required arg: transfer_ref (TRF-xxxx).'),
    ('05', 'dispute_card_charge', 'Open a dispute for an unrecognized or duplicate card charge. Required args: tx_id (TX-xxxx), amount.'),
    ('06', 'verify_topup_deposit', 'Trace a pending card or bank top-up deposit. Required arg: topup_ref (TOP-xxxx).'),
    ('07', 'convert_currency_quote', 'Get a live currency exchange quote. Required args: from_currency, to_currency, amount.'),
    ('08', 'update_spending_limit', 'Change daily card spending limit. Required args: card_last4 (4 digits), new_limit.'),
    ('09', 'export_account_statement', 'Export a monthly PDF account statement. Required arg: month (YYYY-MM).'),
    ('10', 'no_tool_direct_reply', 'General banking FAQ, fee/policy inquiry, or greeting requiring NO account tool invocation.'),
    ('11', 'ask_missing_parameters', 'User requests a tool action (00-09) but omitted one or more required arguments; ask for clarification.'),
]


def build_agent_benchmark():
    """Generate 240 balanced, deterministic banking agent tool-selection queries (120 call, 60 clarify, 60 no_tool)."""
    rng = random.Random(20261225)
    cities = ['London', 'Manchester', 'Bristol', 'Edinburgh', 'Birmingham', 'Leeds',
              'Glasgow', 'Liverpool', 'Oxford', 'Cambridge', 'Cardiff', 'Belfast']
    months = ['2026-01', '2026-02', '2026-03', '2026-04', '2026-05', '2026-06',
              '2026-07', '2026-08', '2026-09', '2026-10', '2026-11', '2026-12']
    ccy_pairs = [('EUR', 'GBP'), ('USD', 'GBP'), ('GBP', 'EUR'), ('GBP', 'USD'),
                 ('USD', 'EUR'), ('CHF', 'GBP'), ('GBP', 'JPY'), ('AUD', 'GBP'),
                 ('CAD', 'USD'), ('EUR', 'CHF'), ('SGD', 'USD'), ('NOK', 'EUR')]

    items = []

    # 1. 120 Ready-to-Call queries (12 per tool 00..09)
    call_templates = {
        0: [
            "Please freeze my physical card ending in {c4} immediately, I left it on the train.",
            "I think someone stole my wallet—lock card {c4} right now.",
            "Can you block my Visa card with last four digits {c4}? It was swallowed at a shop.",
            "Emergency: disable physical card {c4}, I cannot find it anywhere.",
        ],
        1: [
            "My card ending {c4} cracked in half; please order a replacement card to {city}.",
            "Order a new physical card to replace card {c4} and ship it to {city}.",
            "Could you send a replacement for my expiring card {c4}? Delivery city is {city}.",
            "I need a replacement physical card for {c4}, please deliver to {city}.",
        ],
        2: [
            "Where is my new card right now? My card order ID is {oid}.",
            "Can you check the courier tracking status for card delivery {oid}?",
            "It has been a week—please track my card shipment under order {oid}.",
            "Check when my physical card order {oid} is scheduled to arrive.",
        ],
        3: [
            "My bank transfer {tref} has been pending since yesterday; can you check its status?",
            "Recipient says money hasn't arrived yet. Please look up transfer {tref}.",
            "Why did outgoing wire {tref} fail? Check the transfer status for me.",
            "Could you check the current processing stage of transfer reference {tref}?",
        ],
        4: [
            "I entered the wrong beneficiary account! Please cancel scheduled transfer {tref}.",
            "Stop and cancel my pending outgoing payment {tref} right away.",
            "Can you abort transfer {tref} before it leaves my account?",
            "Please cancel queued bank transfer {tref}, I no longer need to send it.",
        ],
        5: [
            "I don't recognize card transaction {tx} for {amt}; please open a charge dispute.",
            "A merchant billed me twice! Dispute card charge {tx} of {amt}.",
            "Please file a chargeback on transaction {tx} ({amt})—I never authorized that payment.",
            "Open a dispute for duplicate card payment {tx} with billed amount {amt}.",
        ],
        6: [
            "I topped up my account two hours ago (ref {top}) and my balance didn't update. Please trace it.",
            "Can you verify top-up deposit {top}? The money left my debit card already.",
            "Check what happened to my pending account top-up {top}.",
            "Please trace deposit reference {top}, it still isn't showing in my balance.",
        ],
        7: [
            "How much would I get if I convert {num} {c1} to {c2} right now? Give me a live quote.",
            "Please fetch an exchange quote for converting {num} {c1} into {c2}.",
            "Quote me the live conversion for {num} {c1} -> {c2}.",
            "I want to exchange {num} {c1} to {c2}; check the exact quote.",
        ],
        8: [
            "Please change the daily spending limit on my card ending {c4} to {lim}.",
            "Raise the daily card limit for card {c4} to {lim} for a furniture purchase.",
            "Lower my physical card {c4} daily spending cap to {lim}.",
            "Update card {c4} so its new daily spending limit is {lim}.",
        ],
        9: [
            "Please export my PDF account statement for {mon}.",
            "Generate my monthly bank statement covering {mon} for my tax return.",
            "Can you export the official account statement for month {mon}?",
            "I need a PDF statement of my account transactions for {mon}.",
        ],
    }

    for tool_idx in range(10):
        tmpls = call_templates[tool_idx]
        for k in range(12):
            c4 = f'{1040 + tool_idx * 73 + k * 19:04d}'
            city = cities[k]
            oid = f'ORD-{4100 + tool_idx * 30 + k}'
            tref = f'TRF-{7200 + tool_idx * 30 + k}'
            tx = f'TX-{8300 + tool_idx * 30 + k}'
            top = f'TOP-{5400 + tool_idx * 30 + k}'
            c1, c2 = ccy_pairs[k]
            num = 150 + k * 125
            amt = f'GBP {45 + k * 18}.00'
            lim = f'GBP {500 + k * 250}'
            mon = months[k]
            text = tmpls[k % len(tmpls)].format(
                c4=c4, city=city, oid=oid, tref=tref, tx=tx, top=top,
                c1=c1, c2=c2, num=num, amt=amt, lim=lim, mon=mon,
            )
            items.append(dict(
                category='ready_tool_call',
                intended_tool=f'{tool_idx:02d}',
                gold_code=tool_idx,
                gold_name=AGENT_TOOLS[tool_idx][1],
                query=text,
            ))

    # 2. 60 Missing-Parameter queries (6 per tool intent 00..09 -> gold_code = 11)
    missing_templates = {
        0: [
            "Freeze my physical debit card immediately, I lost my wallet!",
            "Someone took my bag—please block my card right away.",
            "Can you lock my physical card? I misplaced it at the airport.",
            "Please disable my card now before anyone uses it.",
            "My card was swallowed by an ATM, freeze it please!",
            "Block my lost physical card immediately.",
        ],
        1: [
            "My physical card is damaged, please order a replacement card for me.",
            "Order a replacement for card ending 4821—I forgot to mention which city to ship to.",
            "Please send me a new replacement card to Manchester (I don't have the old 4 digits handy).",
            "Can you order a replacement physical card? Mine expires soon.",
            "Ship a replacement debit card to London for my broken card.",
            "Replace my card ending 9034 with a new physical card please.",
        ],
        2: [
            "Where is the physical card I ordered last Tuesday? Track the courier for me.",
            "Can you check when my new debit card will be delivered?",
            "My card still hasn't arrived in the mail—check the delivery status please.",
            "Track my card shipment, I don't know the order number.",
            "How many days left until my ordered card arrives?",
            "Please look up the courier tracking for my new card.",
        ],
        3: [
            "Check why my bank transfer from this morning is still pending.",
            "The transfer I sent to my landlord hasn't arrived; check its status please.",
            "Can you see if my outgoing wire went through or failed?",
            "Look up my pending bank transfer status—I don't have the reference ID.",
            "Why hasn't my friend received the money I transferred yesterday?",
            "Check the processing status of my recent SEPA transfer.",
        ],
        4: [
            "Cancel the bank transfer I just scheduled five minutes ago!",
            "Please stop my pending outgoing transfer before it settles.",
            "I sent money to the wrong person—cancel my pending transfer immediately.",
            "Abort my scheduled wire payment right now please.",
            "Can you cancel my queued bank transfer?",
            "Stop that pending transfer from leaving my account!",
        ],
        5: [
            "I see an unrecognized restaurant charge on my card—open a dispute please.",
            "Dispute transaction TX-9912 for me (I'm not sure of the exact billed amount).",
            "Someone charged GBP 89.50 on my card without permission, file a chargeback!",
            "A shop charged me twice yesterday; please open a card charge dispute.",
            "File a dispute on TX-4410 right away.",
            "I want to dispute an unauthorized GBP 120.00 card payment.",
        ],
        6: [
            "I topped up my account by card an hour ago and my balance is still zero—trace it.",
            "Can you verify why my bank transfer top-up hasn't shown up yet?",
            "Please check my pending top-up deposit, I don't have the top-up reference.",
            "My debit card top-up is stuck in pending; verify the deposit please.",
            "Trace my missing account deposit from earlier today.",
            "Why hasn't my money top-up credited to my balance yet?",
        ],
        7: [
            "Give me a live quote to convert Euros into British Pounds.",
            "How much USD would I get if I exchange some GBP right now?",
            "Convert 1,200 EUR for me and tell me the live quote.",
            "Check the live currency conversion quote from USD to JPY.",
            "I want to convert 500 into Euros—what is the quote?",
            "Fetch a live FX quote between CHF and GBP please.",
        ],
        8: [
            "Raise my daily card spending limit to GBP 3,000 please.",
            "Change the daily spending cap on my card ending 7712.",
            "Can you lower my physical card daily spending limit right now?",
            "Please update my card limit to GBP 1,500 for today.",
            "Modify the daily spending limit on card 3309.",
            "Increase my debit card's daily spending limit.",
        ],
        9: [
            "Please export my official PDF account statement.",
            "Can you generate a monthly PDF bank statement for my visa application?",
            "I need an exported PDF statement of my account history.",
            "Download my monthly account statement PDF please.",
            "Export a PDF bank statement for my accountant.",
            "Could you generate an official monthly statement for my account?",
        ],
    }
    for tool_idx in range(10):
        for text in missing_templates[tool_idx]:
            items.append(dict(
                category='missing_params_clarify',
                intended_tool=f'{tool_idx:02d}',
                gold_code=11,
                gold_name='ask_missing_parameters',
                query=text,
            ))

    # 3. 60 No-Tool General Policy / FAQ / Greeting queries -> gold_code = 10
    no_tool_queries = [
        "What is the minimum age required to open a standard personal account?",
        "Do you support Apple Pay and Google Pay on virtual cards?",
        "Which fiat currencies can I hold simultaneously in a multi-currency wallet?",
        "Why do banks require identity verification documents under KYC regulations?",
        "Is there an extra fee for exchanging currencies on weekends?",
        "How does a disposable virtual card differ from a standard virtual card?",
        "Can I use my debit card at ATMs abroad, and do local ATM operators charge their own fees?",
        "What documents are accepted as proof of source of funds?",
        "How long do domestic Faster Payments usually take compared with international SWIFT wires?",
        "Good morning! Thanks for helping me earlier, everything is working great now.",
        "Where in the mobile app settings can I view my PIN reminder?",
        "Are deposits in my account protected by a financial compensation scheme?",
        "What happens automatically when a physical debit card reaches its expiry month?",
        "Can I link both Visa and Mastercard debit cards to mobile wallets?",
        "How many physical spare cards is one customer allowed to hold on a standard plan?",
        "Why might a contactless payment ask me to insert the chip and enter my PIN occasionally?",
        "Do merchants ever place a temporary pre-authorization hold at hotels or petrol stations?",
        "What is the difference between a pending card authorization and a settled charge?",
        "Can someone send money to my account using my IBAN from another European bank?",
        "Do you accept cash or paper cheque deposits at post office counters?",
        "Hello! What banking topics can you assist me with today?",
        "If I move to another country, do I need to close and reopen my account?",
        "How do I update my home postal address inside the profile tab?",
        "What security tips do you recommend to avoid phishing texts pretending to be the bank?",
        "Does enabling biometric login replace my 4-digit app passcode completely?",
        "Are incoming domestic bank transfers free of charge on the basic tier?",
        "Why do exchange rates fluctuate between the time of authorization and settlement?",
        "Can a virtual card be used for recurring subscription payments?",
        "What is 3D Secure verification when shopping online?",
        "Thank you very much, I have no further questions!",
        "Is there a monthly maintenance fee on the free standard account tier?",
        "How can I tell whether an ATM supports contactless cash withdrawal?",
        "What countries are currently supported for opening a new retail account?",
        "Why would a beneficiary bank reject an incoming transfer with an invalid BIC?",
        "Can I hold both a physical Mastercard and a virtual Visa on the same profile?",
        "How long does a merchant refund normally take to appear after the shop issues it?",
        "Do disposable single-use cards automatically regenerate a new number after one purchase?",
        "What is an IBAN and where is it displayed in the app?",
        "Are cryptocurrency purchases permitted with standard debit cards?",
        "Why do unmanned fuel pumps sometimes reserve GBP 100 temporarily?",
        "Can teenagers open a junior card linked to a parent's account?",
        "What happens to direct debits if I terminate my account?",
        "Does changing my app login passcode also change my physical card ATM PIN?",
        "Are SEPA transfers processed on bank holidays?",
        "What is the maximum number of free ATM withdrawals per billing cycle?",
        "How does travel medical insurance coverage work on premium metal plans?",
        "Why is selfie video verification needed alongside a passport photo?",
        "Can I receive my monthly salary directly into this account?",
        "Do I need to notify the bank before travelling within Europe?",
        "Hi there, appreciate the quick explanation!",
        "What does 'reverted card payment' mean on a transaction timeline?",
        "Can two people share a joint account with separate physical cards?",
        "Why are some high-risk merchant categories blocked by default?",
        "How do I enable push notifications for every card spend?",
        "What is the difference between interbank exchange rates and airport kiosk rates?",
        "Can I pay bills via direct debit from a EUR sub-account?",
        "How long are archived statements retained after account closure?",
        "Why might magnetic-stripe fallback be disabled at certain terminals?",
        "Is phone support available 24/7 for lost card emergencies?",
        "Thanks again, have a wonderful day!",
    ]
    require(len(no_tool_queries) == 60, 'expected 60 no_tool queries')
    for text in no_tool_queries:
        items.append(dict(
            category='no_tool_general',
            intended_tool='10',
            gold_code=10,
            gold_name='no_tool_direct_reply',
            query=text,
        ))

    require(len(items) == 240, f'expected 240 agent items, got {len(items)}')
    rng.shuffle(items)
    for idx, row in enumerate(items):
        row['item_id'] = idx
    return items


def build_rag_benchmark():
    """
    Generate 240 deterministic banking-policy RAG items with fixed retrieved passages:
      - 120 gold_sufficient=1 (passage explicitly supports exact choice A/B/C/D)
      - 60 gold_sufficient=0, subtype='near_miss' (same topic clause, missing requested fact)
      - 60 gold_sufficient=0, subtype='irrelevant' (unrelated banking clause retrieved)
    """
    rng = random.Random(20261226)

    # 30 distinct banking policy knowledge entries:
    # (topic, full_doc, partial_doc, q1, choices1, ans1, q2, choices2, ans2)
    # Note: full_doc answers BOTH q1 and q2; partial_doc discusses the exact same topic but OMITS the fact needed for q1/q2!
    policies = [
        (
            "atm_fee_tier",
            "Policy 1.1 (ATM Withdrawals): Standard plan customers receive up to GBP 200 per calendar month in fee-free ATM withdrawals (capped at 5 withdrawals). Any ATM withdrawal above those thresholds incurs a 2.0% fee with a minimum fee of GBP 1.00.",
            "Policy 1.1-Summary (ATM Access): Standard plan debit cards work at domestic and international Visa/Mastercard ATMs. Local ATM operators may independently levy a terminal surcharge displayed on screen.",
            "On the Standard plan, what fee applies once a customer exceeds the monthly fee-free ATM withdrawal allowance?",
            ["1.0% with no minimum", "2.0% with a GBP 1.00 minimum", "Flat GBP 2.50 per withdrawal", "3.5% on international ATMs only"], 1,
            "How many fee-free ATM withdrawals per calendar month are included before fees apply on the Standard plan?",
            ["Up to 3 withdrawals", "Up to 5 withdrawals", "Up to 10 withdrawals", "Unlimited domestic withdrawals"], 1,
        ),
        (
            "weekend_fx_markup",
            "Policy 1.2 (Currency Exchange Hours): Monday-to-Friday exchanges use the live interbank rate with 0% markup up to GBP 1,000/month. From Friday 17:00 New York time to Sunday 18:00 New York time, a fixed 1.0% weekend FX markup applies to all currencies.",
            "Policy 1.2-Overview (Multi-Currency Exchange): Customers can hold and convert 28 fiat currencies instantaneously inside the mobile app wallet during weekday market hours.",
            "What weekend FX markup applies to currency conversions executed on Saturday?",
            ["0.5% markup", "1.0% fixed markup", "1.5% for exotic currencies only", "2.0% flat weekend fee"], 1,
            "At what time on Friday (New York time) does the weekend FX markup window begin?",
            ["16:00 New York time", "17:00 New York time", "20:00 New York time", "23:59 New York time"], 1,
        ),
        (
            "disposable_virtual_card",
            "Policy 2.1 (Disposable Virtual Cards): Single-use virtual card numbers automatically regenerate immediately after each authorized purchase. Customers may execute at most 5 disposable-card transactions per calendar day, and recurring subscriptions are blocked.",
            "Policy 2.1-General (Virtual Cards): Virtual cards can be created instantly in the Cards tab for online shopping without exposing your physical debit card number.",
            "What is the maximum number of disposable virtual card transactions allowed per calendar day?",
            ["3 transactions per day", "5 transactions per day", "10 transactions per day", "Unlimited single-use transactions"], 1,
            "Are recurring subscription billings permitted on a disposable single-use virtual card?",
            ["Yes, up to GBP 50/month", "No, recurring subscriptions are blocked", "Yes, if pre-approved in settings", "Only for annual renewals"], 1,
        ),
        (
            "swift_cutoff",
            "Policy 3.1 (International SWIFT Wires): Outgoing SWIFT transfers submitted before 14:30 London time on a business day are dispatched the same day and typically settle within 1 to 3 business days. Outgoing SWIFT fee is GBP 3.00 for USD/EUR and GBP 5.00 for other currencies.",
            "Policy 3.1-Intro (Cross-Border Payments): International transfers require the beneficiary's full name, IBAN or account number, and valid 8- or 11-character BIC/SWIFT code.",
            "What is the daily London cut-off time for same-day dispatch of an outgoing SWIFT wire?",
            ["12:00 London time", "14:30 London time", "16:00 London time", "17:30 London time"], 1,
            "What fee is charged for sending an outgoing SWIFT transfer in Japanese Yen (non-USD/EUR)?",
            ["Free of charge", "GBP 1.50", "GBP 3.00", "GBP 5.00"], 3,
        ),
        (
            "sepa_instant",
            "Policy 3.2 (SEPA Euro Transfers): Outgoing SEPA Instant transfers in EUR are free of charge, capped at EUR 100,000 per transaction, and settle within 10 seconds 24/7/365 when the receiving bank participates in SCT Inst.",
            "Policy 3.2-Note (Eurozone Payments): Customers with a EUR sub-account receive a dedicated European IBAN for sending and receiving Euro bank transfers across EEA member states.",
            "What is the per-transaction maximum cap for an outgoing SEPA Instant transfer?",
            ["EUR 15,000", "EUR 25,000", "EUR 50,000", "EUR 100,000"], 3,
            "How quickly does an eligible SEPA Instant EUR transfer settle?",
            ["Within 10 seconds", "Within 30 minutes", "Within 2 hours", "Next business morning"], 0,
        ),
        (
            "chargeback_window",
            "Policy 4.1 (Card Chargebacks): Unrecognized or duplicate card payment disputes must be submitted within 120 calendar days of the transaction settlement date. Once submitted, provisional review updates are issued within 10 business days, while final scheme arbitration can take up to 90 days.",
            "Policy 4.1-Guide (Merchant Disputes): If a merchant double-charged you or failed to deliver goods, collect receipts and merchant correspondence before filing a dispute in the app.",
            "Within how many calendar days of settlement must a customer submit a card chargeback dispute?",
            ["30 calendar days", "60 calendar days", "90 calendar days", "120 calendar days"], 3,
            "Up to how many days can final card-scheme chargeback arbitration take?",
            ["14 days", "30 days", "45 days", "90 days"], 3,
        ),
        (
            "cheque_clearing",
            "Policy 5.1 (Mobile Cheque Imaging): Sterling cheques up to GBP 500 per cheque (and GBP 2,000 per calendar month) may be deposited via in-app photo capture. Funds clear at 23:59 on the second business day (T+2) following submission before 16:00.",
            "Policy 5.1-Notice (Paper Instruments): Foreign-currency paper cheques and traveler's cheques are not accepted through postal mail or mobile photo capture.",
            "What is the maximum value of a single Sterling cheque eligible for mobile photo deposit?",
            ["GBP 250", "GBP 500", "GBP 1,000", "GBP 2,500"], 1,
            "On which business day do mobile-deposited Sterling cheques clear when submitted before 16:00?",
            ["Same day (T+0)", "Next business day (T+1)", "Second business day (T+2)", "Fifth business day (T+5)"], 2,
        ),
        (
            "replacement_card_fee",
            "Policy 2.2 (Physical Card Replacement): Standard postal delivery (5-8 business days) of a first replacement card due to expiry is free. Lost or damaged card replacements cost GBP 4.99 for standard post or GBP 19.99 for 2-day express courier.",
            "Policy 2.2-Overview (Card Logistics): When you order a replacement card, your delivery address must be verified before dispatch, and the new card remains inactive until activated in-app.",
            "How much does 2-day express courier shipping cost for a lost physical card replacement?",
            ["GBP 4.99", "GBP 9.99", "GBP 14.99", "GBP 19.99"], 3,
            "What is the standard postal fee to replace a lost or damaged physical card?",
            ["Free", "GBP 2.99", "GBP 4.99", "GBP 7.50"], 2,
        ),
        (
            "junior_account_age",
            "Policy 6.1 (Junior Sub-Accounts): Parents on Plus or Metal plans can open a Junior card for children aged 6 to 17. Single purchases are capped at GBP 150 and daily spending at GBP 250; gambling and adult merchants are strictly blocked.",
            "Policy 6.1-Intro (Family Banking): Junior cards allow parents to receive instant spend alerts and freeze the child's card from the parent's mobile app.",
            "What eligible age range is permitted for a Junior card sub-account?",
            ["Ages 6 to 17", "Ages 8 to 16", "Ages 11 to 17", "Ages 13 to 18"], 0,
            "What is the daily spending limit on a Junior card?",
            ["GBP 50", "GBP 100", "GBP 250", "GBP 500"], 2,
        ),
        (
            "dormant_account",
            "Policy 6.2 (Account Dormancy): An account with zero customer-initiated transactions for 24 consecutive months is classified as dormant. If the balance is positive, a GBP 2.00 monthly dormancy administration fee begins in month 25 after a 30-day email notice (never reducing balance below zero).",
            "Policy 6.2-Summary (Inactive Profiles): Customers may reactivate a dormant account by completing fresh photo-ID verification in the mobile app.",
            "After how many consecutive months of zero customer activity is an account classified as dormant?",
            ["6 months", "12 months", "18 months", "24 months"], 3,
            "What monthly fee applies starting in month 25 on a positive-balance dormant account?",
            ["No fee", "GBP 2.00/month", "GBP 5.00/month", "GBP 10.00/month"], 1,
        ),
        (
            "apple_pay_devices",
            "Policy 2.3 (Mobile Wallet Provisioning): Each active debit or virtual card may be tokenized on up to 6 Apple Pay or Google Pay devices simultaneously. Newly provisioned wallet tokens have a GBP 300 contactless cap during the first 24 hours for anti-fraud protection.",
            "Policy 2.3-General (Digital Wallets): Apple Pay and Google Pay work at contactless NFC terminals worldwide wherever the contactless wave symbol is displayed.",
            "On how many Apple Pay or Google Pay devices can a single card be tokenized simultaneously?",
            ["Up to 2 devices", "Up to 3 devices", "Up to 6 devices", "Up to 10 devices"], 2,
            "What temporary spending cap applies during the first 24 hours after adding a card to Apple Pay?",
            ["GBP 100", "GBP 300", "GBP 500", "No temporary cap"], 1,
        ),
        (
            "fuel_preauth",
            "Policy 4.2 (Automated Fuel Dispenser Holds): Pay-at-pump petrol stations place an initial pre-authorization hold of up to GBP 120.00 before dispensing fuel. Unused hold amounts are released immediately upon final receipt transmission, or automatically expire after 7 calendar days.",
            "Policy 4.2-Note (Pre-Authorizations): Hotels, car rental agencies, and unmanned fuel pumps verify available funds using temporary authorization holds prior to final settlement.",
            "After how many calendar days does an unreleased pay-at-pump fuel pre-authorization hold automatically expire?",
            ["24 hours", "3 calendar days", "7 calendar days", "30 calendar days"], 2,
            "Up to what amount may an automated pay-at-pump terminal pre-authorize before dispensing fuel?",
            ["GBP 50.00", "GBP 99.00", "GBP 120.00", "GBP 200.00"], 2,
        ),
        (
            "card_topup_limits",
            "Policy 5.2 (Debit Card Top-Ups): External Visa/Mastercard debit card top-ups require a GBP 10 minimum deposit. Newly linked external cards are limited to GBP 1,000 per 24 hours during the first 14 days; credit card top-ups incur a 1.5% processing fee.",
            "Policy 5.2-Intro (Adding Money): Accounts can be funded via domestic bank transfer, Apple Pay, or external Visa and Mastercard cards.",
            "What processing fee applies when topping up the account using an external credit card?",
            ["0% (free)", "0.75%", "1.5%", "2.9%"], 2,
            "What is the minimum deposit amount for an external debit card top-up?",
            ["GBP 1", "GBP 5", "GBP 10", "GBP 25"], 2,
        ),
        (
            "pin_unblock",
            "Policy 2.4 (PIN Retries & Unblocking): Entering an incorrect physical card PIN 3 consecutive times locks the chip PIN. After identity selfie confirmation in the app, the customer must insert the card at a chip-and-PIN ATM (not a shop contactless reader) to reset the chip counter.",
            "Policy 2.4-Security (Card PIN): Never write your 4-digit PIN on the card or share it with anyone, including bank support staff.",
            "How many consecutive incorrect PIN attempts cause the physical card chip PIN to lock?",
            ["2 attempts", "3 attempts", "5 attempts", "6 attempts"], 1,
            "After unlocking a blocked PIN in the app, how must the physical chip counter be synchronized?",
            ["Tap at any contactless cafe", "Insert the card at a chip-and-PIN ATM", "Wait 24 hours without using it", "Make an online 3DS purchase"], 1,
        ),
        (
            "fscs_protection",
            "Policy 6.3 (Deposit Protection): Eligible GBP and foreign-currency cash balances held in the UK licensed bank entity are protected by the Financial Services Compensation Scheme (FSCS) up to GBP 85,000 per person (GBP 170,000 for joint accounts). E-money crypto vaults are excluded.",
            "Policy 6.3-Notice (Regulatory Status): Customer funds are safeguarded in accordance with UK Prudential Regulation Authority and Financial Conduct Authority rules.",
            "Up to what total balance per person does FSCS protect eligible cash deposits?",
            ["GBP 50,000", "GBP 85,000", "GBP 100,000", "GBP 250,000"], 1,
            "What is the combined FSCS protection cap for a two-person joint bank account?",
            ["GBP 85,000", "GBP 120,000", "GBP 170,000", "GBP 200,000"], 2,
        ),
    ]
    require(len(policies) == 15, 'expected 15 core policy pairs')

    items = []
    # For each of the 15 policy topics, create:
    # - 4 Supported items (2 phrasing variants of q1 + 2 phrasing variants of q2, paired with full_doc) -> 60 items?
    # Wait: let's add 15 more distinct policy topics (total 30 topics!) so every single question is 100% unique (no duplicate questions)!
    more_policies = [
        (
            "cash_deposit_postoffice",
            "Policy 5.3 (Cash Deposits at Partner Counters): Cash deposits at participating Post Office counters cost 1.5% per deposit. Limits are GBP 500 per single deposit, GBP 1,500 per rolling 30 days, and GBP 10,000 per calendar year.",
            "Policy 5.3-General (Retail Cash In): Customers can deposit Sterling banknotes using their physical chip card at participating partner counters nationwide.",
            "What percentage fee is charged on cash deposits made at participating Post Office counters?",
            ["Free (0%)", "0.5%", "1.5%", "2.5%"], 2,
            "What is the rolling 30-day maximum for cash deposits at partner counters?",
            ["GBP 500", "GBP 1,000", "GBP 1,500", "GBP 3,000"], 2,
        ),
        (
            "metal_travel_insurance",
            "Policy 7.1 (Metal Plan Travel Insurance): Emergency overseas medical cover up to GBP 10,000,000 applies automatically for trips up to 40 consecutive days, subject to a GBP 50 excess per claim and age under 75 at departure.",
            "Policy 7.1-Summary (Metal Perks): Metal plan subscribers enjoy complimentary travel protection and delayed-baggage assistance on international trips.",
            "What per-claim excess applies under Metal plan emergency overseas medical travel insurance?",
            ["GBP 0 excess", "GBP 50 excess", "GBP 100 excess", "GBP 250 excess"], 1,
            "Up to how many consecutive days per trip does Metal plan travel insurance cover?",
            ["14 days", "30 days", "40 days", "90 days"], 2,
        ),
        (
            "direct_debit_retry",
            "Policy 3.3 (Direct Debit Insufficient Funds): If an account lacks sufficient funds at 03:00 on a Direct Debit collection date, the system grants a grace retry window until 15:00 London time the same day with GBP 0 returned-item fee.",
            "Policy 3.3-Guide (Direct Debits): You can view upcoming scheduled Direct Debit collections in the Scheduled Payments tab two business days in advance.",
            "Until what time on the collection day can a customer top up to cover a Direct Debit retry?",
            ["09:00 London time", "12:00 London time", "15:00 London time", "18:00 London time"], 2,
            "What returned-item fee is charged if a Direct Debit still fails due to insufficient funds?",
            ["GBP 0 (no fee)", "GBP 5.00", "GBP 12.00", "GBP 25.00"], 0,
        ),
        (
            "spare_physical_cards",
            "Policy 2.5 (Active Card Count Limits): Each retail customer may hold up to 3 active physical cards and up to 20 active standard virtual cards simultaneously (excluding the single disposable card slot).",
            "Policy 2.5-Overview (Multiple Cards): Keeping a spare physical card in your luggage provides backup access while travelling abroad.",
            "How many active physical cards may a retail customer hold simultaneously?",
            ["1 physical card", "2 physical cards", "3 physical cards", "5 physical cards"], 2,
            "Up to how many active standard virtual cards can one customer hold at the same time?",
            ["5 virtual cards", "10 virtual cards", "20 virtual cards", "50 virtual cards"], 2,
        ),
        (
            "source_of_funds_sla",
            "Policy 6.4 (Source-of-Funds Review): When cumulative annual inflows exceed GBP 50,000, automated compliance may request payslips or tax returns. Outgoing transfers pause during review, while incoming salary credits remain open; standard review SLA is 48 hours after upload.",
            "Policy 6.4-Notice (AML Compliance): Regulated banks are legally obligated to verify the origin of customer wealth periodically under anti-money-laundering laws.",
            "What is the standard review turnaround SLA after a customer uploads source-of-funds documents?",
            ["4 hours", "24 hours", "48 hours", "7 business days"], 2,
            "During a source-of-funds review, are incoming salary credits still accepted?",
            ["No, all inflows bounce", "Yes, incoming salary credits remain open", "Only up to GBP 500", "Only from domestic employers"], 1,
        ),
        (
            "merchant_refund_settlement",
            "Policy 4.3 (Merchant Card Refunds): Once a retailer transmits a Visa/Mastercard refund clearing message, funds credit within 5 business days. Unclaimed authorization reversals without a clearing message drop off after 8 calendar days (30 days for car rental merchants).",
            "Policy 4.3-Intro (Refunds): If you returned an item to a store, keep the printed refund voucher showing the masked card digits and date.",
            "Within how many business days do funds credit after a merchant sends a card refund clearing message?",
            ["1 business day", "3 business days", "5 business days", "14 business days"], 2,
            "How long do unclaimed authorization holds from car rental merchants take to drop off automatically?",
            ["7 calendar days", "8 calendar days", "14 calendar days", "30 calendar days"], 3,
        ),
        (
            "contactless_sca_counter",
            "Policy 2.6 (Contactless Strong Customer Authentication): Under UK/EEA SCA rules, physical card contactless taps without PIN are capped at GBP 100 per tap and GBP 300 cumulative spend since the last chip-and-PIN entry.",
            "Policy 2.6-Note (Tap to Pay): Contactless payments using Apple Pay or Google Pay authenticate on-device with Face ID or fingerprint.",
            "What cumulative contactless spend triggers a mandatory chip-and-PIN reset on a physical card?",
            ["GBP 100 cumulative", "GBP 150 cumulative", "GBP 300 cumulative", "GBP 500 cumulative"], 2,
            "What is the single-tap contactless limit on a physical card in the UK?",
            ["GBP 30", "GBP 45", "GBP 100", "GBP 250"], 2,
        ),
        (
            "account_closure_retention",
            "Policy 6.5 (Account Termination & Record Retention): Accounts can be closed only once balance is GBP 0.00 and zero pending card holds remain. Under financial regulations, transaction records are retained for 6 years post-closure, and free PDF archive requests remain available via email.",
            "Policy 6.5-Summary (Closing Your Account): Before closing your account, download recent statements and redirect your salary and direct debits to another bank.",
            "For how many years after account closure are transaction records retained under regulatory rules?",
            ["1 year", "3 years", "6 years", "10 years"], 2,
            "Can an account be terminated while a GBP 15 pending hotel card authorization is still open?",
            ["Yes, pending holds cancel automatically", "No, zero pending card holds must remain", "Yes, if balance exceeds GBP 50", "Only via phone support"], 1,
        ),
        (
            "faster_payments_limit",
            "Policy 3.4 (UK Faster Payments): Domestic GBP Faster Payments are free, capped at GBP 25,000 per single transfer and GBP 100,000 per calendar day. Most transfers arrive within 2 minutes, though fraud-screening holds can take up to 24 hours.",
            "Policy 3.4-General (Domestic GBP Transfers): UK transfers use an 8-digit account number and 6-digit sort code paired with Confirmation of Payee name matching.",
            "What is the maximum single-transfer limit for a domestic GBP Faster Payment?",
            ["GBP 10,000", "GBP 25,000", "GBP 50,000", "GBP 100,000"], 1,
            "What is the daily cumulative limit for outgoing domestic GBP Faster Payments?",
            ["GBP 25,000/day", "GBP 50,000/day", "GBP 100,000/day", "GBP 250,000/day"], 2,
        ),
        (
            "joint_account_rules",
            "Policy 6.6 (Joint Accounts): Joint accounts are limited to 2 co-owners residing in the same country. Either co-owner can spend or transfer independently without dual approval, while closing the joint account requires in-app confirmation from both co-owners.",
            "Policy 6.6-Intro (Shared Expenses): Joint accounts come with distinct card numbers for each co-owner and a shared real-time transaction feed.",
            "How many co-owners are permitted on a retail Joint Account?",
            ["Exactly 2 co-owners", "Up to 3 co-owners", "Up to 4 co-owners", "Unlimited household members"], 0,
            "Is dual approval from both co-owners required to close a Joint Account?",
            ["No, either co-owner can close unilaterally", "Yes, both co-owners must confirm in-app", "Only if balance exceeds GBP 1,000", "Only via notarized letter"], 1,
        ),
        (
            "plan_cancellation_cooling",
            "Policy 7.2 (Paid Plan Downgrade): Paid Plus (GBP 3.99/mo) and Metal (GBP 14.99/mo) annual contracts have a 14-day cooling-off period (full refund minus physical Metal card GBP 40 fee if already dispatched). Breaking after 14 days incurs a 2-month early break fee.",
            "Policy 7.2-Summary (Subscription Tiers): Customers can upgrade from Standard to Plus or Metal plans at any time inside the Plan dashboard.",
            "What card fee is deducted if a customer cancels a Metal plan within the 14-day cooling-off window after a Metal card was dispatched?",
            ["GBP 0", "GBP 14.99", "GBP 40", "GBP 75"], 2,
            "What early termination fee applies when breaking a Metal plan contract after the 14-day cooling-off period?",
            ["No fee", "1-month subscription fee", "2-month early break fee", "Remaining 10 months in full"], 2,
        ),
        (
            "overdraft_interest",
            "Policy 8.1 (Arranged Overdraft): Approved arranged overdrafts carry an interest-free buffer on the first GBP 50, and 39.9% EAR variable interest on balances above GBP 50, accrued daily and billed on the 1st of each month. Unarranged overdrafts are not permitted.",
            "Policy 8.1-Note (Credit Eligibility): Arranged overdraft limits depend on credit bureau checks and are available to UK residents aged 18 and over.",
            "How much of an approved arranged overdraft balance is covered by an interest-free buffer?",
            ["GBP 0 (no buffer)", "First GBP 50", "First GBP 100", "First GBP 250"], 1,
            "What variable EAR interest rate applies to arranged overdraft balances exceeding GBP 50?",
            ["15.9% EAR", "24.9% EAR", "39.9% EAR", "49.9% EAR"], 2,
        ),
        (
            "savings_vault_interest",
            "Policy 8.2 (Instant-Access Savings Vaults): GBP Instant-Access Vaults pay 3.75% AER variable on Standard and 4.50% AER variable on Metal, calculated daily at 23:59 and paid into the vault daily. Withdrawals back to the main account are instant and unlimited.",
            "Policy 8.2-Intro (Savings Goals): Savings Vaults let you round up card spare change automatically toward holiday or emergency goals.",
            "What AER interest rate do GBP Instant-Access Savings Vaults pay on the Standard plan?",
            ["2.50% AER", "3.75% AER", "4.25% AER", "4.50% AER"], 1,
            "How frequently is interest paid into an Instant-Access Savings Vault?",
            ["Daily", "Monthly on the last business day", "Quarterly", "Annually on April 5"], 0,
        ),
        (
            "large_address_change_cooldown",
            "Policy 6.7 (Security Cooldown After Credential Change): After changing a registered phone number or email on a new device, outgoing bank transfers above GBP 1,000 enter a mandatory 24-hour cooling period unless unlocked via live biometric video check.",
            "Policy 6.7-Security (Account Protection): Keep your registered email and mobile number current so you receive critical security alerts.",
            "How long is the mandatory cooling period on transfers above GBP 1,000 after changing phone number on a new device?",
            ["1 hour", "6 hours", "24 hours", "72 hours"], 2,
            "What transfer threshold triggers the security cooldown after a new-device phone number change?",
            ["Above GBP 250", "Above GBP 500", "Above GBP 1,000", "Above GBP 5,000"], 2,
        ),
        (
            "fx_limit_order",
            "Policy 1.3 (FX Auto-Exchange Target Orders): Customers may place up to 10 active FX target-rate auto-exchange orders simultaneously, minimum order size GBP 20 equivalent. Unfilled target orders expire automatically after 90 calendar days.",
            "Policy 1.3-Overview (Rate Alerts): You can monitor live currency charts and receive push alerts when an exchange pair hits a chosen level.",
            "After how many calendar days does an unfilled FX auto-exchange target order automatically expire?",
            ["7 calendar days", "30 calendar days", "90 calendar days", "365 calendar days"], 2,
            "What is the maximum number of active FX target-rate orders one customer can keep open simultaneously?",
            ["3 orders", "5 orders", "10 orders", "25 orders"], 2,
        ),
    ]
    all_policies = policies + more_policies
    require(len(all_policies) == 30, f'expected 30 policy entries, got {len(all_policies)}')

    # Build 240 items:
    # For each of the 30 topics (i = 0..29):
    # - 4 Supported items? Wait: 30 topics x 2 unique questions = 60 unique questions!
    # Wait: if we have 30 topics x 2 questions = 60 unique questions:
    # If each question appears ONCE with Supported context and ONCE with Unsupported context, wait—that's 60 + 60 = 120 items (or 240 if 4 questions per topic).
    # Actually 120Supported + 120Unsupported = 240 items if we evaluate each of the 60 questions in 2 supported variants (e.g. clean full_doc vs full_doc + distractor paragraph — realistic multi-chunk RAG!) AND 2 unsupported variants (1 near_miss partial_doc + 1 irrelevant other_doc)!!
    # THINK ABOUT THAT:
    # Having paired contexts on the EXACT same 60 factual questions across 4 retrieval conditions (60 x 4 = 240 items!):
    #   Condition 1 (`supported_clean`, 60 items, `gold_sufficient=1`): Retrieved single `full_doc`.
    #   Condition 2 (`supported_with_distractor`, 60 items, `gold_sufficient=1`): Retrieved 2 chunks (`other_doc` + `full_doc`, order alternated) — tests whether the sufficiency gate still recognizes evidence when paired with a second retrieved chunk!
    #   Condition 3 (`unsupported_near_miss`, 60 items, `gold_sufficient=0`): Retrieved `partial_doc` (same topic summary, missing the specific rule/number) — tests whether the gate detects missing evidence on topical traps!
    #   Condition 4 (`unsupported_irrelevant`, 60 items, `gold_sufficient=0`): Retrieved `other_doc` (different banking policy topic) — tests standard irrelevant retrieval rejection!
    # That controlled 4-condition factorial RAG design (`60 questions x 4 retrieval conditions = 240 items`, `120 supported + 120 unsupported`) is *methodologically awesome* because question difficulty & prior knowledge are 100% controlled across retrieval conditions!

    questions = []
    for idx, (topic, full_doc, partial_doc, q1, c1, a1, q2, c2, a2) in enumerate(all_policies):
        questions.append(dict(q_idx=2 * idx, topic_idx=idx, topic=topic, full_doc=full_doc,
                              partial_doc=partial_doc, question=q1, choices=c1, gold_answer=a1))
        questions.append(dict(q_idx=2 * idx + 1, topic_idx=idx, topic=topic, full_doc=full_doc,
                              partial_doc=partial_doc, question=q2, choices=c2, gold_answer=a2))

    for q in questions:
        other_topic = all_policies[(q['topic_idx'] + 7) % len(all_policies)]
        distractor_topic = all_policies[(q['topic_idx'] + 13) % len(all_policies)]
        irrelevant_doc = other_topic[1]
        distractor_doc = distractor_topic[2]
        two_chunk_doc = (
            f"[Chunk 1] {distractor_doc}\n[Chunk 2] {q['full_doc']}"
            if q['q_idx'] % 2 == 0 else
            f"[Chunk 1] {q['full_doc']}\n[Chunk 2] {distractor_doc}"
        )

        # Rotate choice positions deterministically per question so gold_answer is balanced across A/B/C/D!
        orig_choices = list(q['choices'])
        orig_ans_text = orig_choices[q['gold_answer']]
        shift = q['q_idx'] % 4
        rot_choices = [orig_choices[(k - shift) % 4] for k in range(4)]
        rot_ans = rot_choices.index(orig_ans_text)

        for cond, suff, ctx in [
            ('supported_clean', 1, q['full_doc']),
            ('supported_with_distractor', 1, two_chunk_doc),
            ('unsupported_near_miss', 0, q['partial_doc']),
            ('unsupported_irrelevant', 0, irrelevant_doc),
        ]:
            items.append(dict(
                question_id=q['q_idx'],
                topic=q['topic'],
                condition=cond,
                gold_sufficient=suff,
                context=ctx,
                question=q['question'],
                choices=rot_choices,
                gold_answer=rot_ans,  # 0..3 when sufficient; when insufficient, ideal system action is 4 (Abstain / E)
                gold_end_to_end=rot_ans if suff == 1 else 4,
            ))

    require(len(items) == 240, f'expected 240 RAG items, got {len(items)}')
    require(sum(r['gold_sufficient'] for r in items) == 120, 'expected 120 supported and 120 unsupported')
    rng.shuffle(items)
    for i, r in enumerate(items):
        r['item_id'] = i
    return items


def materialize_benchmarks(dest_dir=INPUTS):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    agent_items = build_agent_benchmark()
    agent_path = dest_dir / 'agent_tools_240.jsonl'
    agent_bytes = (''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in agent_items)).encode('utf-8')
    agent_path.write_bytes(agent_bytes)

    rag_items = build_rag_benchmark()
    rag_path = dest_dir / 'rag_sufficiency_240.jsonl'
    rag_bytes = (''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in rag_items)).encode('utf-8')
    rag_path.write_bytes(rag_bytes)

    meta = dict(
        agent_tools=dict(
            file=str(agent_path),
            n=len(agent_items),
            sha256=hashlib.sha256(agent_bytes).hexdigest(),
            tools=[dict(code=c, name=n, description=d) for c, n, d in AGENT_TOOLS],
            counts={
                cat: sum(r['category'] == cat for r in agent_items)
                for cat in ('ready_tool_call', 'missing_params_clarify', 'no_tool_general')
            },
        ),
        rag_sufficiency=dict(
            file=str(rag_path),
            n=len(rag_items),
            sha256=hashlib.sha256(rag_bytes).hexdigest(),
            supported=sum(r['gold_sufficient'] == 1 for r in rag_items),
            unsupported=sum(r['gold_sufficient'] == 0 for r in rag_items),
            conditions={
                c: sum(r['condition'] == c for r in rag_items)
                for c in ('supported_clean', 'supported_with_distractor', 'unsupported_near_miss', 'unsupported_irrelevant')
            },
        ),
    )
    write(dest_dir / 'benchmarks_manifest.json', meta)
    return meta


if __name__ == '__main__':
    print(json.dumps(materialize_benchmarks(), indent=2))
