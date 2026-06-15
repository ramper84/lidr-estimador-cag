"""
Mock meeting transcripts for use in tests and local development.

Each entry is a realistic requirements session between a client and a dev team,
long enough to exercise prompt construction, cache key generation, and the full
estimate pipeline without hitting a live LLM.
"""

# ---------------------------------------------------------------------------
# 1. Multi-tenant SaaS HR platform — complex, many integrations
# ---------------------------------------------------------------------------
TRANSCRIPT_HR_PLATFORM = """
Meeting: Requirements gathering — HR Management SaaS Platform
Date: 2026-06-10
Attendees: Laura (Product Owner), Diego (Tech Lead), Sara (UX), Ramón (Estimator)

Ramón: Let's start with the big picture. What are we building?

Laura: We need a multi-tenant SaaS platform for small and mid-size companies to manage
their entire HR lifecycle — from recruiting to offboarding. Each company gets its own
isolated workspace. We're targeting 50 to 500 employees per tenant.

Diego: Multi-tenancy from day one means we need proper data isolation. Are we talking
schema-per-tenant or row-level security?

Laura: The legal team is pushing for schema-per-tenant because of GDPR. Each client's
data must be completely isolated. We also need audit logs for every data mutation.

Ramón: Got it. What modules are in scope for v1?

Laura: Six modules. First, the employee directory — full profile management, org chart,
custom fields per company, and document storage (contracts, IDs). Second, recruiting —
job postings, applicant tracking with Kanban board, interview scheduling integrated with
Google Calendar and Outlook, and offer letter generation with e-signature via DocuSign.

Sara: On the UX side, the recruiting module needs to feel like a modern ATS. Candidates
also get a portal to track their application status.

Laura: Third module is onboarding. New hires complete a digital checklist — sign
documents, fill out their profile, enroll in benefits. The checklist is configurable per
company and per role. Fourth is time and attendance — clock in/out via web and mobile
(iOS and Android), manager approval flows, integration with their existing payroll
providers (we need to support at least ADP and BambooHR exports in v1).

Diego: That payroll integration is going to be tricky. ADP has a REST API but BambooHR
export is CSV-based. We'll need a transformation layer.

Laura: Fifth is performance reviews — configurable review cycles (quarterly, annual),
360-degree feedback, goal tracking, and a calibration view for HR managers. Sixth is
reporting and analytics — a dashboard with KPIs (headcount, attrition, time-to-hire),
and the ability to export any report to Excel or PDF.

Ramón: What about roles and permissions?

Laura: Three system roles: Super Admin (us), Company Admin (the HR manager), and
Employee. But Company Admins need to be able to create custom roles with granular
permissions per module. Think: a "Recruiter" role that can see recruiting but not
payroll exports.

Diego: We'll need a proper RBAC system then, not just booleans on the user model.

Laura: Exactly. Also, we need SSO support. SAML 2.0 at minimum, and ideally OAuth
with Google Workspace and Microsoft Entra. Companies want their employees to log in
with their existing credentials.

Sara: The UX will be in English and Spanish for v1. RTL support is out of scope but
the i18n framework should be set up so we can add it later.

Ramón: What's the tech stack preference?

Diego: Backend: Python FastAPI with PostgreSQL. Frontend: React with TypeScript. Mobile:
React Native for the clock in/out feature — we only need that one screen on mobile for
v1, not a full app. Infrastructure on AWS, containerized with Docker, CI/CD via GitHub
Actions.

Laura: We need to be GDPR and SOC 2 Type I compliant at launch. That means data
encryption at rest and in transit, right to erasure flows, and access logs.

Ramón: Timeline expectations?

Laura: The board wants an MVP in 6 months with the first three modules (directory,
recruiting, onboarding). Full platform in 12 months.

Diego: The team would be 3 senior full-stack devs, 1 mobile dev (part-time for the
React Native screen), 1 UX designer, 1 QA engineer, and a DevOps engineer part-time.

Laura: We also need a product walkthrough video and a help center (we can do that
after launch). API documentation for the integrations is a must-have for launch.
"""

# ---------------------------------------------------------------------------
# 2. Real-time logistics tracking platform — IoT, maps, high throughput
# ---------------------------------------------------------------------------
TRANSCRIPT_LOGISTICS_TRACKING = """
Meeting: Requirements session — Real-Time Fleet & Logistics Tracking Platform
Date: 2026-06-11
Attendees: Carlos (CTO, client), Marta (Operations Director, client),
           Ana (Backend Lead), Javier (Estimator)

Javier: Carlos, can you describe the current situation and what you need to replace?

Carlos: We have a logistics operation with 320 trucks across 4 countries — Spain,
Portugal, France, and Morocco. Right now drivers call dispatchers on the phone to
report their position and status. It's a disaster. We lose packages, miss SLAs, and
have zero visibility. We need a platform that gives us real-time tracking of every
vehicle and shipment.

Ana: Are the trucks already equipped with any hardware?

Carlos: We're buying 320 GPS trackers — Teltonika FMC130 units. They push MQTT
messages every 30 seconds with lat/lng, speed, engine status, fuel level, and door
open/close events. We need a backend that ingests this stream.

Ana: 320 devices × 2 messages per minute = roughly 640 MQTT messages per minute at
steady state. That's manageable with a proper broker setup. We'll probably use
HiveMQ or AWS IoT Core.

Javier: What does the dispatcher interface look like?

Marta: A live map — we want to see every truck as a moving dot on a map, color-coded
by status: en route, idle, delayed, delivering. Clicking a truck shows its current
delivery manifest, driver name, phone, next stops, and ETA. Dispatchers need to be
able to send text alerts to drivers through the platform (we'll give drivers a simple
Android app — basic, just receive alerts and confirm deliveries).

Carlos: The driver app also needs offline support. Drivers go through tunnels and dead
zones. Confirmations should queue and sync when connectivity resumes.

Ana: So we need an offline-first mobile app with a sync queue. That adds complexity.

Javier: What about the shipment side — how do orders enter the system?

Marta: We have a TMS (Transport Management System) called CargoWise. It generates
a CSV export of the day's manifest every morning at 6am. For v1, we'll import that
CSV. In v2 we want a proper CargoWise API integration.

Carlos: Each manifest line is a stop: address, time window, package count, weight,
special handling flags (fragile, refrigerated). The system needs to show the planned
route vs. actual on the map.

Javier: Route optimization — are you doing that in the platform or in CargoWise?

Marta: CargoWise does the initial routing. We just need to display planned vs. actual
and flag deviations — if a driver is more than 15 minutes behind the ETA or goes
off-route by more than 2km, the dispatcher gets an alert.

Ana: We'll need geofencing logic and ETA recalculation using live traffic. That means
a routing API — Google Maps Platform or HERE.

Carlos: Use HERE. We already have a contract with them.

Javier: Reporting requirements?

Marta: Daily operational report: on-time delivery rate, average deviation, fuel
consumption per truck, km per truck. Weekly KPI report per driver. Exportable to PDF
and Excel. We also need a public tracking link for end customers — they get a URL where
they can see their package's estimated arrival, updated in real time.

Carlos: That customer-facing page needs to be branded with our logo. No login required,
just the tracking code.

Ana: Is there a notification requirement for customers?

Carlos: Yes — SMS when the driver is 30 minutes away. We'll use Twilio.

Javier: Infrastructure and scale expectations?

Carlos: 320 trucks now, potentially 800 in 18 months if we expand to Italy and Germany.
The platform needs to handle that without a full rebuild.

Ana: We should design the MQTT ingestion layer to be horizontally scalable from the
start. Kubernetes on AWS, probably EKS. Time-series data for GPS positions — I'm
thinking InfluxDB or TimescaleDB.

Carlos: Security is important. Drivers authenticate with a PIN on the app. Dispatchers
use SSO with our existing Okta setup. All communications encrypted. GDPR applies for
driver location data in Europe — we need a data retention policy and right to erasure.

Javier: Timeline?

Carlos: We need the core platform — live map, driver app, CSV import, basic alerts —
in 4 months. The customer tracking page and reporting in month 5. CargoWise API in
month 7.
"""

# ---------------------------------------------------------------------------
# 3. Community e-learning platform — content-heavy, payment, video streaming
# ---------------------------------------------------------------------------
TRANSCRIPT_ELEARNING_PLATFORM = """
Meeting: Discovery session — Community E-Learning Platform for Coding Bootcamps
Date: 2026-06-12
Attendees: Patricia (Founder), Tomás (Head of Curriculum), Elena (UX Lead),
           Iván (Estimator)

Iván: Patricia, tell me about the product vision.

Patricia: We run a coding bootcamp — 200 students per cohort, three cohorts per year.
Right now everything is scattered: lessons on Notion, assignments on Google Classroom,
video calls on Zoom, payments on Stripe manually invoiced. We want a single platform
that is our campus. Students log in, do everything there. Instructors manage their
content there. We sell the platform to other bootcamps as a SaaS after we validate it
ourselves.

Iván: So you're building for your own school first, then productizing it. What's the
must-have feature list for v1?

Tomás: Content management first. Instructors need to create courses structured as
modules and lessons. Lessons can be: video (we upload to Vimeo, embed here), markdown
text with code blocks (syntax-highlighted, with a copy button), quizzes (multiple
choice and fill-in-the-blank), and coding challenges with an in-browser code editor
and test runner.

Iván: The in-browser code runner — which languages?

Tomás: Python and JavaScript for v1. We run tests using pytest and Jest respectively.
We need to sandbox the execution — students shouldn't be able to run arbitrary shell
commands.

Elena: The code editor should be Monaco Editor (same as VS Code). Students expect that
quality. Syntax highlighting, autocomplete for standard library, and a split panel
showing the test results.

Patricia: Second big feature: cohort management. An admin can create a cohort, add
students, assign a curriculum (which courses, in which order, with unlock dates — you
can't access week 3 until you've completed week 2), and set the start/end date.

Iván: Do students self-enroll or are they added by admins?

Patricia: Both. For our own cohorts, admins enroll students. For the SaaS version,
bootcamp owners might want a landing page with self-enrollment and payment. So we need
a simple checkout flow: student picks a cohort, pays, and is enrolled. Stripe for
payments. Stripe Checkout if possible to minimize PCI scope.

Tomás: Third feature is the live session integration. We do Zoom calls twice a day.
The platform should let instructors schedule a live session, students see it in their
calendar view, and when it's time, there's a "Join Zoom" button that opens the Zoom
meeting. We're not replacing Zoom, just integrating the scheduling.

Elena: Students also need a progress tracker — percentage of lessons completed, quiz
scores, assignment grades. And a streak counter (days in a row with activity) to drive
engagement.

Iván: Assignments — how do those work?

Tomás: Instructors upload a prompt (PDF or markdown). Students submit either a GitHub
repo URL or upload a ZIP file. Instructor reviews in the platform, leaves inline
comments, and gives a grade (0–100 or pass/fail). Students get a notification when
graded. We want a simple rubric builder too so grading is consistent.

Patricia: Community features are important too. A discussion forum per lesson — like
a comments section. Students ask questions, instructors or other students answer.
Upvoting, markdown support in comments. No separate Slack or Discord — we want it
all here.

Elena: Notifications: email for grades, new replies on a thread the student
participated in, and a reminder 30 minutes before a live session. In-app notification
bell too.

Iván: Authentication?

Patricia: Email/password with email verification. Google OAuth as an alternative.
Instructors and students are separate roles. We'll add a "Bootcamp Owner" role for the
SaaS version who can manage their own instructors and students.

Iván: What about mobile?

Elena: Responsive web for now — no native app. But the video lessons and code editor
must work on tablets. Code challenges on mobile are out of scope.

Patricia: We need a marketing landing page too. Not part of the app, but hosted on the
same domain. We'll use Webflow for that — just need the dev team to make sure the
subdomain routing works (app.domain.com for the platform, www for Webflow).

Iván: Analytics for instructors?

Tomás: Per-lesson completion rate, average quiz score, where students drop off in the
curriculum. A simple dashboard per cohort. No need for real-time — daily aggregation
is fine.

Patricia: Infrastructure: we want to deploy on Railway or Render for simplicity. We
don't have a DevOps person. The backend should be Django (we have Django experience
in-house). PostgreSQL. For the code sandbox we've heard good things about Piston API
— can we use that?

Iván: Piston is a good call for sandboxed code execution. It handles Python and JS,
has a public API, and removes the need to run containers ourselves. One less thing to
maintain.

Patricia: Timeline is 5 months to launch with our September cohort. After that we
iterate based on student feedback before opening to other bootcamps.
"""

# ---------------------------------------------------------------------------
# Convenience mapping for parametrised tests
# ---------------------------------------------------------------------------
ALL_TRANSCRIPTS = {
    "hr_platform": TRANSCRIPT_HR_PLATFORM,
    "logistics_tracking": TRANSCRIPT_LOGISTICS_TRACKING,
    "elearning_platform": TRANSCRIPT_ELEARNING_PLATFORM,
}
