# Architecture

~~~mermaid
flowchart TD
    IBB["İBB HAL · HTTP JSON"] --> Collect["Scheduled source collection"]
    FX["TCMB USD/EUR · HTTP XML"] --> Collect
    Scheduler --> Collect
    Collect --> Validate["Availability, identifiers, units and price checks"]
    Validate --> Snapshot["Candidate snapshot"]
    Snapshot --> Features["As-of lags, rolling and calendar features"]
    Features --> Prep["Saved preprocessing and ordered features"]
    Prep --> Price["Six regression models"]
    Prep --> Direction["Three independent direction classifiers"]
    Snapshot --> Key["Product series ID"]
    Key --> Cluster["Fixed historical cluster catalogue"]
    Price --> Combine["Combined forecast and eligibility"]
    Direction --> Combine
    Cluster --> Combine
    Combine --> Cache["Candidate SQLite cache"]
    Cache --> Gate["Validate and atomically activate"]
    Gate --> API["FastAPI REST API"]
    API --> UI["Frontend · integration pending handoff"]
~~~

The API serves one snapshot generation per request. Publication prepares a separate candidate, validates predictions and cache, then activates it atomically. An unavailable or invalid candidate leaves the previous good snapshot available. Scheduling, source replay, HTTP parity, locking and fallback were tested. Permanent Scheduler installation and first-new-publication activation remain operational checks. The update flow uses saved estimators.

The interface boundary is JSON over FastAPI. CORS accepts configured origins. The cluster lookup uses historical labels and serves no label for series outside the catalogue.
