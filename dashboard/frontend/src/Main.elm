module Main exposing (main)

import Browser
import Dict exposing (Dict)
import Html exposing (Html, a, button, datalist, div, form, h1, h2, h3, header, img, input, label, main_, option, p, section, select, span, table, tbody, td, text, textarea, th, thead, tr)
import Html.Attributes exposing (attribute, class, colspan, disabled, for, href, id, placeholder, rel, selected, target, title, type_, value)
import Html.Events exposing (on, onClick, onInput, onMouseEnter, onMouseLeave, onSubmit, preventDefaultOn, stopPropagationOn)
import Http
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Process
import Svg exposing (Svg)
import Svg.Attributes as SvgAttr
import Task
import Time


-- MAIN


main : Program Flags Model Msg
main =
    Browser.element
        { init = init
        , update = update
        , subscriptions = subscriptions
        , view = view
        }



-- TYPES


type alias Flags =
    { today : String
    }


type AuthState
    = CheckingAuth
    | Unauthenticated
    | Authenticated


type RemoteData
    = Loading
    | Loaded DashboardData
    | Failed String


type alias DateRange =
    { start : String
    , end : String
    , preset : String
    }


type alias Summary =
    { totalSpendUsd : Float
    , attributedSpendUsd : Float
    , unattributedSpendUsd : Float
    , reviewCount : Int
    , uniquePrsReviewed : Int
    , avgCostPerReviewUsd : Float
    , successCount : Int
    , errorCount : Int
    , successRatePct : Float
    , errorRatePct : Float
    , avgDurationMs : Float
    , evalRunCount : Int
    , evalSpendUsd : Float
    , evalUniquePrs : Int
    }


type alias DailySpend =
    { date : String
    , spendUsd : Float
    , reviewCount : Int
    , costSpans : Int
    }


type alias PrCostRow =
    { prNumber : Int
    , prUrl : String
    , reviewCount : Int
    , attributedCostUsd : Float
    , attributedReviews : Int
    , errorCount : Int
    , evalRunCount : Int
    , evalCostUsd : Float
    , models : List String
    , lastReviewedAt : String
    }


type alias EvalPrCostRow =
    { prNumber : Int
    , prUrl : String
    , evalRunCount : Int
    , attributedCostUsd : Float
    , attributedRuns : Int
    , errorCount : Int
    , models : List String
    , lastRunAt : String
    }


type alias RecentReview =
    { traceId : String
    , prNumber : Maybe Int
    , prUrl : String
    , timestamp : String
    , costUsd : Maybe Float
    , costAttributed : Bool
    , model : String
    , durationMs : Float
    , status : String
    , verdict : String
    , errorMessage : String
    }


type alias KindCounts =
    { prReview : Int
    , recheck : Int
    , followup : Int
    , planner : Int
    , other : Int
    }


type alias DatasetCase =
    { caseId : String
    , shortId : String
    , prNumber : Maybe Int
    , prUrl : String
    , kind : String
    , source : String
    , isFeedback : Bool
    , polarity : String
    , summary : String
    , expectedPreview : String
    }


type alias DatasetStats =
    { available : Bool
    , error : String
    , datasetId : String
    , datasetName : String
    , revision : Int
    , caseCount : Int
    , feedbackCaseCount : Int
    , seedCaseCount : Int
    , positiveFeedbackCount : Int
    , negativeFeedbackCount : Int
    , unlabeledFeedbackCount : Int
    , approvalRatePct : Maybe Float
    , kindCounts : KindCounts
    , recentCases : List DatasetCase
    }


type alias DashboardData =
    { range : DateRange
    , repository : String
    , serviceName : String
    , summary : Summary
    , dailySpend : List DailySpend
    , costPerPr : List PrCostRow
    , evalCostPerPr : List EvalPrCostRow
    , recentReviews : List RecentReview
    , dataset : DatasetStats
    }


type alias TodoStageCounts =
    { toTest : Int
    , testing : Int
    , readyForMaintainer : Int
    , done : Int
    }


type alias TodoItem =
    { number : Int
    , title : String
    , url : String
    , status : String
    , stage : String
    , age : String
    , sharedAt : String
    , githubLogin : String
    , githubUrl : String
    , avatarUrl : String
    , discordId : String
    , discordUrl : String
    , claimedBy : String
    , claimedAt : String
    , maintainer : String
    , notes : String
    , cardSource : String
    , updatedAt : String
    }


type alias TodoPayload =
    { available : Bool
    , repository : String
    , detail : String
    , total : Int
    , unclaimed : Int
    , openCount : Int
    , stageCounts : TodoStageCounts
    , knownPeople : List String
    , items : List TodoItem
    }


type alias TodoCardDraft =
    { number : Int
    , stage : String
    , claimedBy : String
    , maintainer : String
    , notes : String
    }


type alias TodoOptimisticPatch =
    { stage : Maybe String
    , claimedBy : Maybe String
    , maintainer : Maybe String
    , notes : Maybe String
    }


type alias PendingTodoMutation =
    { seq : Int
    , number : Int
    , patch : TodoOptimisticPatch
    }


type alias AddPrDraft =
    { prInput : String
    , stage : String
    , claimedBy : String
    , maintainer : String
    , notes : String
    }


type alias RestartingState =
    { retryAfterSeconds : Int
    , countdownSeconds : Int
    , elapsedSeconds : Int
    , attempts : Int
    , requestInFlight : Bool
    }


type TodoRemote
    = TodoIdle
    | TodoLoading
    | TodoRestarting RestartingState
    | TodoLoaded TodoPayload
    | TodoFailed String


type alias InsightsMetrics =
    { memberCount : String
    , memberJoins : String
    , memberLeaves : String
    , messages : String
    , activeMembers : String
    , topChannels : String
    }


type alias InsightsTotals =
    { latestMemberCount : Maybe Int
    , memberCountChange : Maybe Int
    , joins : Maybe Int
    , leaves : Maybe Int
    , netMembers : Maybe Int
    , messages : Maybe Int
    , uniqueActiveMembers : Maybe Int
    , avgDailyActiveMembers : Maybe Float
    , peakDailyActiveMembers : Maybe Int
    , avgDailyMessages : Maybe Float
    }


type alias InsightsDailyPoint =
    { date : String
    , memberCount : Maybe Int
    , joins : Maybe Int
    , leaves : Maybe Int
    , messages : Maybe Int
    , activeMembers : Maybe Int
    }


type alias InsightsChannelRow =
    { channelId : String
    , channelName : String
    , messages : Int
    , sharePct : Float
    }


type alias InsightsPayload =
    { available : Bool
    , guildId : String
    , guildName : String
    , days : Int
    , startDate : String
    , endDate : String
    , detail : String
    , metrics : InsightsMetrics
    , warnings : List String
    , totals : InsightsTotals
    , daily : List InsightsDailyPoint
    , topChannels : List InsightsChannelRow
    }


type InsightsRemote
    = InsightsIdle
    | InsightsLoading
    | InsightsRestarting RestartingState
    | InsightsLoaded InsightsPayload
    | InsightsFailed String


type InsightsChart
    = ChartMembers
    | ChartJoinsLeaves
    | ChartMessages
    | ChartActive


type alias ContributorEvidence =
    { signal : String
    , description : String
    , score : Float
    , depth : Int
    , path : List String
    , url : String
    , messageUrl : String
    , snippet : String
    , modifiers : List String
    }


type alias ContributorMetrics =
    { mergedPrs : Int
    , openPrs : Int
    , closedUnmergedPrs : Int
    , issuesOpened : Int
    , reviewsComments : Int
    , firstContributionAt : String
    , lastContributionAt : String
    , contributions30d : Int
    , contributions90d : Int
    , discordMessages30d : Int
    , discordMessages90d : Int
    , discordActiveDays30d : Int
    , discordActiveDays90d : Int
    , ariaReviewedPrs : Int
    , coauthoredPrs : Int
    , mergeRate : Float
    , earnedRoles : List String
    , activityTier : String
    , refreshedAt : String
    }


type alias ContributorRow =
    { contributorKey : String
    , discordUserId : Maybe String
    , discordUsername : String
    , discordDisplayName : String
    , discordLeftServer : Bool
    , githubLogin : Maybe String
    , githubId : Maybe Int
    , githubUrl : String
    , mappingSource : String
    , confidence : Float
    , evidence : List ContributorEvidence
    , isMaintainerOrStaff : Bool
    , firstSeen : String
    , lastSeen : String
    , updatedAt : String
    , metrics : ContributorMetrics
    }


type alias ContributorPrItem =
    { prNumber : Int
    , role : String
    , title : String
    , state : String
    , createdAt : String
    , mergedAt : String
    , url : String
    }


type alias ContributorPrsPage =
    { contributorKey : String
    , total : Int
    , offset : Int
    , hasMore : Bool
    , prs : List ContributorPrItem
    }


type alias ContributorPrsState =
    { items : List ContributorPrItem
    , total : Int
    , hasMore : Bool
    , loading : Bool
    , error : Maybe String
    }


type alias ContributorCandidate =
    { discordUserId : String
    , discordUsername : String
    , discordDisplayName : String
    , discordLeftServer : Bool
    , githubLogin : String
    , githubId : Maybe Int
    , githubUrl : String
    , score : Float
    , status : String
    , evidence : List ContributorEvidence
    , updatedAt : String
    }


type alias ContributorsRoleCounts =
    { contributor : Int
    , ossChampion : Int
    , agentBuilder : Int
    , providerWizard : Int
    }


type alias ContributorsSummary =
    { total : Int
    , mapped : Int
    , active30d : Int
    , lowConfidenceCandidates : Int
    , byRole : ContributorsRoleCounts
    }


type alias ContributorsPayload =
    { available : Bool
    , repository : String
    , detail : String
    , summary : ContributorsSummary
    , total : Int
    , page : Int
    , pageSize : Int
    , totalPages : Int
    , hasMore : Bool
    , contributors : List ContributorRow
    , candidates : List ContributorCandidate
    }


defaultContributorsPageSize : Int
defaultContributorsPageSize =
    50


type ContributorsRemote
    = ContributorsIdle
    | ContributorsLoading
    | ContributorsRestarting RestartingState
    | ContributorsLoaded ContributorsPayload
    | ContributorsFailed String


type ContributorsViewMode
    = ViewAllContributors
    | ViewLowConfidenceCandidates


type ContributorsLinkFilter
    = LinkAll
    | LinkDiscordMapped
    | LinkGithubOnly


type ContributorSortField
    = SortMergedPrs
    | SortActivity30d
    | SortLastContribution
    | SortConfidence
    | SortTier
    | SortDiscordName
    | SortGithubLogin


type alias VerifiedMemberRow =
    { discordUserId : String
    , discordUsername : String
    , discordGlobalName : String
    , email : String
    , emailVerified : Bool
    , githubLogin : String
    , githubUrl : String
    , guildId : String
    , roleAssignedAt : String
    , verifiedAt : String
    , updatedAt : String
    }


type alias VerifiedMembersSummary =
    { total : Int
    , emailVerified : Int
    , roleAssigned : Int
    , githubLinked : Int
    }


type alias VerifiedMembersPayload =
    { available : Bool
    , detail : String
    , total : Int
    , filteredTotal : Int
    , summary : VerifiedMembersSummary
    , limit : Int
    , offset : Int
    , hasMore : Bool
    , members : List VerifiedMemberRow
    }


type VerifiedMembersRemote
    = VerifiedMembersIdle
    | VerifiedMembersLoading
    | VerifiedMembersRestarting RestartingState
    | VerifiedMembersLoaded VerifiedMembersPayload
    | VerifiedMembersFailed String


type VerificationMetricsWindow
    = VerifyWindow7d
    | VerifyWindow30d
    | VerifyWindowAll


type alias VerificationFunnelSummary =
    { joined : Int
    , verifyStarted : Int
    , verifyDenied : Int
    , verifyError : Int
    , verified : Int
    , leftBeforeVerifying : Int
    , stillUnverified : Int
    , verifiedOutsideCohort : Int
    , verifiedBeforeTracking : Int
    , verifiedFromEarlierCohort : Int
    , untrackedClicks : Int
    , unattributedClicks : Int
    }


type alias VerificationFunnelDerived =
    { joinToVerifyRate : Maybe Float
    , clickToVerifyRate : Maybe Float
    , bounceRate : Maybe Float
    , medianTimeToVerifySeconds : Maybe Float
    }


type alias VerificationFunnelDay =
    { date : String
    , joined : Int
    , verifyStarted : Int
    , verified : Int
    , leftBeforeVerifying : Int
    , stillUnverified : Int
    , verifyDenied : Int
    , verifyError : Int
    , verifiedOutsideCohort : Int
    }


type alias VerificationMetricsPayload =
    { available : Bool
    , detail : String
    , guildId : String
    , window : String
    , startDate : String
    , endDate : String
    , membersIntent : Bool
    , summary : VerificationFunnelSummary
    , derived : VerificationFunnelDerived
    , byDay : List VerificationFunnelDay
    }


type VerificationMetricsRemote
    = VerificationMetricsIdle
    | VerificationMetricsLoading
    | VerificationMetricsRestarting RestartingState
    | VerificationMetricsLoaded VerificationMetricsPayload
    | VerificationMetricsFailed String


type DashboardTab
    = Reviews
    | Todo
    | Insights
    | Contributors
    | VerifiedMembers


type alias Model =
    { today : String
    , authState : AuthState
    , passwordInput : String
    , loginError : Maybe String
    , loginSubmitting : Bool
    , startInput : String
    , endInput : String
    , activePreset : String
    , dashboard : RemoteData
    , hoveredDayIndex : Maybe Int
    , prFilter : String
    , tab : DashboardTab
    , todo : TodoRemote
    , todoFilter : String
    , todoAssigneeFilter : String
    , todoHideDone : Bool
    , claimName : String
    , todoServerPayload : Maybe TodoPayload
    , todoPendingMutations : List PendingTodoMutation
    , todoRequestSeq : Int
    , todoBaseSeq : Int
    , todoCardBaseSeq : Dict Int Int
    , todoError : Maybe String
    , todoDraggingPr : Maybe Int
    , todoDragOverStage : Maybe String
    , todoEditingCard : Maybe TodoCardDraft
    , todoAddOpen : Bool
    , todoAddDraft : AddPrDraft
    , todoAddBusy : Bool
    , insights : InsightsRemote
    , insightsDays : Int
    , insightsHover : Maybe ( InsightsChart, Int )
    , contributors : ContributorsRemote
    , contributorsFilter : String
    , contributorsTierFilter : String
    , contributorsSourceFilter : String
    , contributorsLinkFilter : ContributorsLinkFilter
    , contributorsRoleFilter : String
    , contributorsViewMode : ContributorsViewMode
    , contributorsSortField : ContributorSortField
    , contributorsSortDesc : Bool
    , contributorsPage : Int
    , contributorsPageSize : Int
    , contributorsRefreshing : Bool
    , contributorsRequestSeq : Int
    , contributorsSearchSeq : Int
    , expandedContributorKey : Maybe String
    , contributorPrs : Dict String ContributorPrsState
    , contributorsCardMonth : String
    , verifiedMembers : VerifiedMembersRemote
    , verifiedMembersFilter : String
    , verifiedMembersRefreshing : Bool
    , verifiedMembersRequestSeq : Int
    , verifiedMembersSearchSeq : Int
    , verificationMetrics : VerificationMetricsRemote
    , verificationMetricsWindow : VerificationMetricsWindow
    , verificationMetricsRequestSeq : Int
    }


type Msg
    = GotDashboard (Result ApiError DashboardData)
    | PasswordChanged String
    | SubmitLogin
    | GotLogin (Result ApiError Bool)
    | ClickLogout
    | GotLogout (Result Http.Error ())
    | SelectPreset String
    | StartDateChanged String
    | EndDateChanged String
    | ApplyCustomRange
    | RefreshNow
    | HoverDay Int
    | ClearHoverDay
    | PrFilterChanged String
    | SelectTab DashboardTab
    | GotTodo (Result ApiError TodoPayload)
    | TodoFilterChanged String
    | TodoAssigneeFilterChanged String
    | ToggleTodoHideDone
    | ClaimNameChanged String
    | ClaimPr Int
    | ReleasePr Int
    | GotClaim Int (Result ApiError TodoPayload)
    | MoveTodoStage Int String
    | DragStartPr Int
    | DragEndPr
    | DragOverStage String
    | DragLeaveStage String
    | DropOnStage String
    | OpenTodoCard Int
    | CloseTodoCard
    | EditCardStageChanged String
    | EditCardClaimedByChanged String
    | EditCardMaintainerChanged String
    | EditCardNotesChanged String
    | SaveTodoCard
    | HandoffTodoCard
    | GotTodoCardUpdate Int (Result ApiError TodoPayload)
    | OpenAddPrModal
    | CloseAddPrModal
    | AddPrInputChanged String
    | AddPrStageChanged String
    | AddPrClaimedByChanged String
    | AddPrMaintainerChanged String
    | AddPrNotesChanged String
    | SubmitAddPr
    | GotAddPr (Result ApiError TodoPayload)
    | NoOp
    | GotInsights (Result ApiError InsightsPayload)
    | SelectInsightsDays Int
    | HoverInsights InsightsChart Int
    | ClearHoverInsights
    | GotContributors Int (Result ApiError ContributorsPayload)
    | ContributorsFilterChanged String
    | ContributorsSearchDebounced Int
    | ContributorsTierFilterChanged String
    | ContributorsSourceFilterChanged String
    | SelectContributorsLinkFilter ContributorsLinkFilter
    | SelectContributorsRoleFilter String
    | SelectContributorsViewMode ContributorsViewMode
    | SortContributorsBy ContributorSortField
    | SelectContributorsPage Int
    | ToggleExpandContributor String
    | LoadMoreContributorPrs String
    | GotContributorPrs String Bool (Result ApiError ContributorPrsPage)
    | ContributorsCardMonthChanged String
    | GotVerifiedMembers Int (Result ApiError VerifiedMembersPayload)
    | VerifiedMembersFilterChanged String
    | VerifiedMembersSearchDebounced Int
    | GotVerificationMetrics Int (Result ApiError VerificationMetricsPayload)
    | SelectVerificationMetricsWindow VerificationMetricsWindow
    | RestartingTick


type ApiError
    = Unauthorized
    | WorkerRestarting Int
    | ServerMessage Int String
    | NetworkProblem String


defaultRestartRetrySeconds : Int
defaultRestartRetrySeconds =
    10


maxRestartingSeconds : Int
maxRestartingSeconds =
    180


restartingTimeoutMessage : String
restartingTimeoutMessage =
    "Aria is still redeploying or unreachable after 3 minutes. Please try again."


initRestartingState : Int -> RestartingState
initRestartingState retryAfter =
    let
        clamped =
            clamp 1 60 retryAfter
    in
    { retryAfterSeconds = clamped
    , countdownSeconds = clamped
    , elapsedSeconds = 0
    , attempts = 1
    , requestInFlight = False
    }


nextRestartingAfterResponse :
    Maybe RestartingState
    -> Int
    -> (RestartingState -> remote)
    -> (String -> remote)
    -> remote
nextRestartingAfterResponse existing retryAfter toRestarting toFailed =
    let
        clamped =
            clamp 1 60 retryAfter
    in
    case existing of
        Just state ->
            if state.elapsedSeconds >= maxRestartingSeconds then
                toFailed restartingTimeoutMessage

            else
                toRestarting
                    { state
                        | retryAfterSeconds = clamped
                        , countdownSeconds = clamped
                        , attempts = state.attempts + 1
                        , requestInFlight = False
                    }

        Nothing ->
            toRestarting (initRestartingState clamped)


stepRestarting :
    RestartingState
    -> Cmd Msg
    -> (RestartingState -> remote)
    -> (String -> remote)
    -> ( remote, Cmd Msg )
stepRestarting state retryCmd toRestarting toFailed =
    let
        nextElapsed =
            state.elapsedSeconds + 1
    in
    if state.requestInFlight then
        ( toRestarting { state | elapsedSeconds = nextElapsed }, Cmd.none )

    else if nextElapsed >= maxRestartingSeconds then
        ( toFailed restartingTimeoutMessage, Cmd.none )

    else if state.countdownSeconds <= 1 then
        ( toRestarting
            { state
                | elapsedSeconds = nextElapsed
                , countdownSeconds = 0
                , requestInFlight = True
            }
        , retryCmd
        )

    else
        ( toRestarting
            { state
                | elapsedSeconds = nextElapsed
                , countdownSeconds = state.countdownSeconds - 1
            }
        , Cmd.none
        )


subscriptions : Model -> Sub Msg
subscriptions model =
    if model.authState /= Authenticated then
        Sub.none

    else
        let
            needsTick =
                case model.tab of
                    Todo ->
                        case model.todo of
                            TodoRestarting _ ->
                                True

                            _ ->
                                False

                    Insights ->
                        case model.insights of
                            InsightsRestarting _ ->
                                True

                            _ ->
                                False

                    Contributors ->
                        case model.contributors of
                            ContributorsRestarting _ ->
                                True

                            _ ->
                                False

                    VerifiedMembers ->
                        case ( model.verifiedMembers, model.verificationMetrics ) of
                            ( VerifiedMembersRestarting _, _ ) ->
                                True

                            ( _, VerificationMetricsRestarting _ ) ->
                                True

                            _ ->
                                False

                    Reviews ->
                        False
        in
        if needsTick then
            Time.every 1000 (\_ -> RestartingTick)

        else
            Sub.none



-- INIT


init : Flags -> ( Model, Cmd Msg )
init flags =
    let
        today =
            if String.length flags.today == 10 then
                flags.today

            else
                "2026-01-01"

        mtdStart =
            monthStart today

        initialModel =
            { today = today
            , authState = CheckingAuth
            , passwordInput = ""
            , loginError = Nothing
            , loginSubmitting = False
            , startInput = mtdStart
            , endInput = today
            , activePreset = "mtd"
            , dashboard = Loading
            , hoveredDayIndex = Nothing
            , prFilter = ""
            , tab = Reviews
            , todo = TodoIdle
            , todoFilter = ""
            , todoAssigneeFilter = ""
            , todoHideDone = False
            , claimName = ""
            , todoServerPayload = Nothing
            , todoPendingMutations = []
            , todoRequestSeq = 0
            , todoBaseSeq = 0
            , todoCardBaseSeq = Dict.empty
            , todoError = Nothing
            , todoDraggingPr = Nothing
            , todoDragOverStage = Nothing
            , todoEditingCard = Nothing
            , todoAddOpen = False
            , todoAddDraft = emptyAddPrDraft ""
            , todoAddBusy = False
            , insights = InsightsIdle
            , insightsDays = 30
            , insightsHover = Nothing
            , contributors = ContributorsIdle
            , contributorsFilter = ""
            , contributorsTierFilter = ""
            , contributorsSourceFilter = ""
            , contributorsLinkFilter = LinkAll
            , contributorsRoleFilter = ""
            , contributorsViewMode = ViewAllContributors
            , contributorsSortField = SortMergedPrs
            , contributorsSortDesc = True
            , contributorsPage = 1
            , contributorsPageSize = defaultContributorsPageSize
            , contributorsRefreshing = False
            , contributorsRequestSeq = 0
            , contributorsSearchSeq = 0
            , expandedContributorKey = Nothing
            , contributorPrs = Dict.empty
            , contributorsCardMonth = String.left 7 today
            , verifiedMembers = VerifiedMembersIdle
            , verifiedMembersFilter = ""
            , verifiedMembersRefreshing = False
            , verifiedMembersRequestSeq = 0
            , verifiedMembersSearchSeq = 0
            , verificationMetrics = VerificationMetricsIdle
            , verificationMetricsWindow = VerifyWindow30d
            , verificationMetricsRequestSeq = 0
            }
    in
    ( initialModel, fetchDashboard mtdStart today )



-- UPDATE


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        GotDashboard (Ok data) ->
            ( { model
                | authState = Authenticated
                , dashboard = Loaded data
                , startInput = data.range.start
                , endInput = data.range.end
                , activePreset = data.range.preset
                , hoveredDayIndex = Nothing
              }
            , Cmd.none
            )

        GotDashboard (Err Unauthorized) ->
            ( { model
                | authState = Unauthenticated
                , dashboard = Loading
                , loginSubmitting = False
              }
            , Cmd.none
            )

        GotDashboard (Err (ServerMessage _ detail)) ->
            ( { model
                | authState = Authenticated
                , dashboard = Failed detail
              }
            , Cmd.none
            )

        GotDashboard (Err (WorkerRestarting _)) ->
            ( { model
                | authState = Authenticated
                , dashboard = Failed "Aria is redeploying, this usually takes about a minute."
              }
            , Cmd.none
            )

        GotDashboard (Err (NetworkProblem detail)) ->
            ( { model
                | authState = Authenticated
                , dashboard = Failed detail
              }
            , Cmd.none
            )

        PasswordChanged val ->
            ( { model | passwordInput = val, loginError = Nothing }, Cmd.none )

        SubmitLogin ->
            if String.isEmpty (String.trim model.passwordInput) then
                ( { model | loginError = Just "Enter the dashboard password." }, Cmd.none )

            else
                ( { model | loginSubmitting = True, loginError = Nothing }
                , postLogin model.passwordInput
                )

        GotLogin (Ok _) ->
            ( { model
                | authState = Authenticated
                , passwordInput = ""
                , loginError = Nothing
                , loginSubmitting = False
                , dashboard = Loading
              }
            , fetchDashboard model.startInput model.endInput
            )

        GotLogin (Err Unauthorized) ->
            ( { model
                | loginSubmitting = False
                , loginError = Just "Invalid password. Please try again."
              }
            , Cmd.none
            )

        GotLogin (Err (ServerMessage _ detail)) ->
            ( { model
                | loginSubmitting = False
                , loginError = Just detail
              }
            , Cmd.none
            )

        GotLogin (Err (WorkerRestarting _)) ->
            ( { model
                | loginSubmitting = False
                , loginError = Just "Aria is redeploying, please try again in a minute."
              }
            , Cmd.none
            )

        GotLogin (Err (NetworkProblem detail)) ->
            ( { model
                | loginSubmitting = False
                , loginError = Just detail
              }
            , Cmd.none
            )

        ClickLogout ->
            ( { model
                | authState = Unauthenticated
                , dashboard = Loading
                , todo = TodoIdle
                , todoServerPayload = Nothing
                , todoPendingMutations = []
                , todoBaseSeq = 0
                , todoCardBaseSeq = Dict.empty
                , todoEditingCard = Nothing
                , todoAddOpen = False
                , todoDraggingPr = Nothing
                , todoDragOverStage = Nothing
                , insights = InsightsIdle
                , insightsHover = Nothing
                , contributors = ContributorsIdle
                , contributorsRoleFilter = ""
                , contributorsPage = 1
                , contributorsRefreshing = False
                , contributorsRequestSeq = model.contributorsRequestSeq + 1
                , expandedContributorKey = Nothing
                , verifiedMembers = VerifiedMembersIdle
                , verifiedMembersFilter = ""
                , verifiedMembersRefreshing = False
                , verifiedMembersRequestSeq = model.verifiedMembersRequestSeq + 1
                , verificationMetrics = VerificationMetricsIdle
                , verificationMetricsRequestSeq = model.verificationMetricsRequestSeq + 1
                , passwordInput = ""
                , loginError = Nothing
              }
            , postLogout
            )

        GotLogout _ ->
            ( model, Cmd.none )

        SelectPreset preset ->
            let
                ( newStart, newEnd ) =
                    case preset of
                        "7d" ->
                            ( subtractDays 6 model.today, model.today )

                        "14d" ->
                            ( subtractDays 13 model.today, model.today )

                        "30d" ->
                            ( subtractDays 29 model.today, model.today )

                        _ ->
                            ( monthStart model.today, model.today )
            in
            ( { model
                | startInput = newStart
                , endInput = newEnd
                , activePreset = preset
                , dashboard = Loading
                , hoveredDayIndex = Nothing
              }
            , fetchDashboard newStart newEnd
            )

        StartDateChanged val ->
            ( { model | startInput = val, activePreset = "custom" }, Cmd.none )

        EndDateChanged val ->
            ( { model | endInput = val, activePreset = "custom" }, Cmd.none )

        ApplyCustomRange ->
            ( { model | dashboard = Loading, hoveredDayIndex = Nothing }
            , fetchDashboard model.startInput model.endInput
            )

        RefreshNow ->
            case model.tab of
                Todo ->
                    case model.todo of
                        TodoRestarting state ->
                            if state.requestInFlight then
                                ( model, Cmd.none )

                            else
                                ( { model
                                    | todo = TodoRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                    , todoError = Nothing
                                  }
                                , fetchTodo
                                )

                        _ ->
                            ( { model | todo = TodoLoading, todoError = Nothing }, fetchTodo )

                Insights ->
                    case model.insights of
                        InsightsRestarting state ->
                            if state.requestInFlight then
                                ( model, Cmd.none )

                            else
                                ( { model
                                    | insights = InsightsRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                    , insightsHover = Nothing
                                  }
                                , fetchInsights model.insightsDays
                                )

                        _ ->
                            ( { model | insights = InsightsLoading, insightsHover = Nothing }
                            , fetchInsights model.insightsDays
                            )

                Reviews ->
                    ( { model | dashboard = Loading, hoveredDayIndex = Nothing }
                    , fetchDashboard model.startInput model.endInput
                    )

                Contributors ->
                    case model.contributors of
                        ContributorsRestarting state ->
                            if state.requestInFlight then
                                ( model, Cmd.none )

                            else
                                let
                                    nextSeq =
                                        model.contributorsRequestSeq + 1

                                    nextModel =
                                        { model
                                            | contributors = ContributorsRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                            , contributorsRequestSeq = nextSeq
                                        }
                                in
                                ( nextModel
                                , fetchContributors nextModel nextSeq
                                )

                        _ ->
                            requestContributors False model

                VerifiedMembers ->
                    let
                        ( m1, membersCmd ) =
                            case model.verifiedMembers of
                                VerifiedMembersRestarting state ->
                                    if state.requestInFlight then
                                        ( model, Cmd.none )

                                    else
                                        let
                                            nextSeq =
                                                model.verifiedMembersRequestSeq + 1

                                            nextModel =
                                                { model
                                                    | verifiedMembers = VerifiedMembersRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                                    , verifiedMembersRequestSeq = nextSeq
                                                }
                                        in
                                        ( nextModel
                                        , fetchVerifiedMembers nextModel.verifiedMembersFilter nextSeq
                                        )

                                _ ->
                                    requestVerifiedMembers False model

                        ( m2, metricsCmd ) =
                            requestVerificationMetrics False m1
                    in
                    ( m2, Cmd.batch [ membersCmd, metricsCmd ] )

        HoverDay idx ->
            ( { model | hoveredDayIndex = Just idx }, Cmd.none )

        ClearHoverDay ->
            ( { model | hoveredDayIndex = Nothing }, Cmd.none )

        PrFilterChanged val ->
            ( { model | prFilter = val }, Cmd.none )

        SelectTab tab ->
            case tab of
                Reviews ->
                    ( { model | tab = Reviews }, Cmd.none )

                Todo ->
                    case model.todo of
                        TodoIdle ->
                            ( { model | tab = Todo, todo = TodoLoading, todoError = Nothing }, fetchTodo )

                        TodoFailed _ ->
                            ( { model | tab = Todo, todo = TodoLoading, todoError = Nothing }, fetchTodo )

                        TodoRestarting state ->
                            if state.requestInFlight then
                                ( { model | tab = Todo }, Cmd.none )

                            else
                                ( { model
                                    | tab = Todo
                                    , todo = TodoRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                  }
                                , fetchTodo
                                )

                        _ ->
                            ( { model | tab = Todo }, Cmd.none )

                Insights ->
                    case model.insights of
                        InsightsIdle ->
                            ( { model | tab = Insights, insights = InsightsLoading, insightsHover = Nothing }
                            , fetchInsights model.insightsDays
                            )

                        InsightsFailed _ ->
                            ( { model | tab = Insights, insights = InsightsLoading, insightsHover = Nothing }
                            , fetchInsights model.insightsDays
                            )

                        InsightsRestarting state ->
                            if state.requestInFlight then
                                ( { model | tab = Insights }, Cmd.none )

                            else
                                ( { model
                                    | tab = Insights
                                    , insights = InsightsRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                  }
                                , fetchInsights model.insightsDays
                                )

                        _ ->
                            ( { model | tab = Insights }, Cmd.none )

                Contributors ->
                    case model.contributors of
                        ContributorsIdle ->
                            requestContributors True { model | tab = Contributors }

                        ContributorsFailed _ ->
                            requestContributors True { model | tab = Contributors }

                        ContributorsRestarting state ->
                            if state.requestInFlight then
                                ( { model | tab = Contributors }, Cmd.none )

                            else
                                let
                                    nextSeq =
                                        model.contributorsRequestSeq + 1

                                    nextModel =
                                        { model
                                            | tab = Contributors
                                            , contributors = ContributorsRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                            , contributorsRequestSeq = nextSeq
                                        }
                                in
                                ( nextModel
                                , fetchContributors nextModel nextSeq
                                )

                        _ ->
                            ( { model | tab = Contributors }, Cmd.none )

                VerifiedMembers ->
                    let
                        withTab =
                            { model | tab = VerifiedMembers }

                        ( m1, membersCmd ) =
                            case withTab.verifiedMembers of
                                VerifiedMembersIdle ->
                                    requestVerifiedMembers True withTab

                                VerifiedMembersFailed _ ->
                                    requestVerifiedMembers True withTab

                                VerifiedMembersRestarting state ->
                                    if state.requestInFlight then
                                        ( withTab, Cmd.none )

                                    else
                                        let
                                            nextSeq =
                                                withTab.verifiedMembersRequestSeq + 1

                                            nextModel =
                                                { withTab
                                                    | verifiedMembers = VerifiedMembersRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                                    , verifiedMembersRequestSeq = nextSeq
                                                }
                                        in
                                        ( nextModel
                                        , fetchVerifiedMembers nextModel.verifiedMembersFilter nextSeq
                                        )

                                _ ->
                                    ( withTab, Cmd.none )

                        ( m2, metricsCmd ) =
                            case m1.verificationMetrics of
                                VerificationMetricsIdle ->
                                    requestVerificationMetrics True m1

                                VerificationMetricsFailed _ ->
                                    requestVerificationMetrics True m1

                                VerificationMetricsRestarting state ->
                                    if state.requestInFlight then
                                        ( m1, Cmd.none )

                                    else
                                        let
                                            nextMetricsSeq =
                                                m1.verificationMetricsRequestSeq + 1

                                            nextMetricsModel =
                                                { m1
                                                    | verificationMetrics = VerificationMetricsRestarting { state | requestInFlight = True, countdownSeconds = 0 }
                                                    , verificationMetricsRequestSeq = nextMetricsSeq
                                                }
                                        in
                                        ( nextMetricsModel
                                        , fetchVerificationMetrics nextMetricsModel.verificationMetricsWindow nextMetricsSeq
                                        )

                                _ ->
                                    ( m1, Cmd.none )
                    in
                    ( m2, Cmd.batch [ membersCmd, metricsCmd ] )

        GotTodo (Ok payload) ->
            let
                displayed =
                    applyPendingTodoMutations model.todoCardBaseSeq model.todoPendingMutations payload
            in
            ( { model
                | authState = Authenticated
                , todo = TodoLoaded displayed
                , todoServerPayload = Just payload
              }
            , Cmd.none
            )

        GotTodo (Err Unauthorized) ->
            ( { model
                | authState = Unauthenticated
                , todo = TodoIdle
                , todoServerPayload = Nothing
                , todoPendingMutations = []
                , todoBaseSeq = 0
                , todoCardBaseSeq = Dict.empty
                , loginSubmitting = False
              }
            , Cmd.none
            )

        GotTodo (Err (WorkerRestarting retryAfter)) ->
            let
                existing =
                    case model.todo of
                        TodoRestarting state ->
                            Just state

                        _ ->
                            Nothing
            in
            ( { model
                | authState = Authenticated
                , todo = nextRestartingAfterResponse existing retryAfter TodoRestarting TodoFailed
              }
            , Cmd.none
            )

        GotTodo (Err (ServerMessage _ detail)) ->
            ( { model | authState = Authenticated, todo = TodoFailed detail }, Cmd.none )

        GotTodo (Err (NetworkProblem detail)) ->
            ( { model | authState = Authenticated, todo = TodoFailed detail }, Cmd.none )

        TodoFilterChanged val ->
            ( { model | todoFilter = val }, Cmd.none )

        TodoAssigneeFilterChanged val ->
            ( { model | todoAssigneeFilter = val }, Cmd.none )

        ToggleTodoHideDone ->
            ( { model | todoHideDone = not model.todoHideDone }, Cmd.none )

        ClaimNameChanged val ->
            ( { model | claimName = val, todoError = Nothing }, Cmd.none )

        ClaimPr number ->
            let
                name =
                    String.trim model.claimName
            in
            if String.isEmpty name then
                ( { model | todoError = Just "Enter your name before claiming a PR." }, Cmd.none )

            else
                let
                    nextStage =
                        case findTodoItem model.todo number of
                            Just item ->
                                if item.stage == "to_test" && item.status /= "merged" && item.status /= "closed" then
                                    Just "testing"

                                else
                                    Nothing

                            Nothing ->
                                Nothing

                    patch =
                        { stage = nextStage
                        , claimedBy = Just name
                        , maintainer = Nothing
                        , notes = Nothing
                        }
                in
                startOptimisticTodoMutation model number patch (\reqSeq -> postClaim reqSeq number name)

        ReleasePr number ->
            let
                patch =
                    { stage = Nothing
                    , claimedBy = Just ""
                    , maintainer = Nothing
                    , notes = Nothing
                    }
            in
            startOptimisticTodoMutation model number patch (\reqSeq -> postRelease reqSeq number)

        GotClaim reqSeq result ->
            handleTodoMutationResult reqSeq result model

        MoveTodoStage number targetStage ->
            moveCardStage model number targetStage

        DragStartPr number ->
            ( { model | todoDraggingPr = Just number, todoError = Nothing }, Cmd.none )

        DragEndPr ->
            ( { model | todoDraggingPr = Nothing, todoDragOverStage = Nothing }, Cmd.none )

        DragOverStage stageKey ->
            if model.todoDragOverStage == Just stageKey then
                ( model, Cmd.none )

            else
                ( { model | todoDragOverStage = Just stageKey }, Cmd.none )

        DragLeaveStage stageKey ->
            if model.todoDragOverStage == Just stageKey then
                ( { model | todoDragOverStage = Nothing }, Cmd.none )

            else
                ( model, Cmd.none )

        DropOnStage targetStage ->
            case model.todoDraggingPr of
                Just prNum ->
                    moveCardStage
                        { model | todoDraggingPr = Nothing, todoDragOverStage = Nothing }
                        prNum
                        targetStage

                Nothing ->
                    ( { model | todoDragOverStage = Nothing }, Cmd.none )

        OpenTodoCard number ->
            case findTodoItem model.todo number of
                Just item ->
                    ( { model
                        | todoEditingCard =
                            Just
                                { number = item.number
                                , stage = item.stage
                                , claimedBy = item.claimedBy
                                , maintainer = item.maintainer
                                , notes = item.notes
                                }
                        , todoError = Nothing
                      }
                    , Cmd.none
                    )

                Nothing ->
                    ( model, Cmd.none )

        CloseTodoCard ->
            ( { model | todoEditingCard = Nothing }, Cmd.none )

        EditCardStageChanged val ->
            ( { model | todoEditingCard = Maybe.map (\d -> { d | stage = val }) model.todoEditingCard }, Cmd.none )

        EditCardClaimedByChanged val ->
            ( { model | todoEditingCard = Maybe.map (\d -> { d | claimedBy = val }) model.todoEditingCard }, Cmd.none )

        EditCardMaintainerChanged val ->
            ( { model | todoEditingCard = Maybe.map (\d -> { d | maintainer = val }) model.todoEditingCard }, Cmd.none )

        EditCardNotesChanged val ->
            ( { model | todoEditingCard = Maybe.map (\d -> { d | notes = val }) model.todoEditingCard }, Cmd.none )

        SaveTodoCard ->
            case model.todoEditingCard of
                Just draft ->
                    let
                        trimmedClaimed =
                            String.trim draft.claimedBy

                        remembered =
                            if String.isEmpty trimmedClaimed then
                                model.claimName

                            else
                                trimmedClaimed

                        patch =
                            { stage = Just draft.stage
                            , claimedBy = Just trimmedClaimed
                            , maintainer = Just (String.trim draft.maintainer)
                            , notes = Just (String.trim draft.notes)
                            }
                    in
                    startOptimisticTodoMutation
                        { model
                            | claimName = remembered
                            , todoEditingCard = Nothing
                        }
                        draft.number
                        patch
                        (\reqSeq -> postUpdateTodoCard reqSeq draft)

                Nothing ->
                    ( model, Cmd.none )

        HandoffTodoCard ->
            case model.todoEditingCard of
                Just draft ->
                    let
                        updatedDraft =
                            { draft | stage = "ready_for_maintainer" }

                        trimmedClaimed =
                            String.trim updatedDraft.claimedBy

                        remembered =
                            if String.isEmpty trimmedClaimed then
                                model.claimName

                            else
                                trimmedClaimed

                        patch =
                            { stage = Just "ready_for_maintainer"
                            , claimedBy = Just trimmedClaimed
                            , maintainer = Just (String.trim updatedDraft.maintainer)
                            , notes = Just (String.trim updatedDraft.notes)
                            }
                    in
                    startOptimisticTodoMutation
                        { model
                            | claimName = remembered
                            , todoEditingCard = Nothing
                        }
                        updatedDraft.number
                        patch
                        (\reqSeq -> postUpdateTodoCard reqSeq updatedDraft)

                Nothing ->
                    ( model, Cmd.none )

        GotTodoCardUpdate reqSeq result ->
            handleTodoMutationResult reqSeq result model

        OpenAddPrModal ->
            ( { model
                | todoAddOpen = True
                , todoAddDraft = emptyAddPrDraft model.claimName
                , todoError = Nothing
              }
            , Cmd.none
            )

        CloseAddPrModal ->
            ( { model | todoAddOpen = False, todoAddBusy = False }, Cmd.none )

        AddPrInputChanged val ->
            let
                draft =
                    model.todoAddDraft
            in
            ( { model | todoAddDraft = { draft | prInput = val }, todoError = Nothing }, Cmd.none )

        AddPrStageChanged val ->
            let
                draft =
                    model.todoAddDraft
            in
            ( { model | todoAddDraft = { draft | stage = val } }, Cmd.none )

        AddPrClaimedByChanged val ->
            let
                draft =
                    model.todoAddDraft
            in
            ( { model | todoAddDraft = { draft | claimedBy = val } }, Cmd.none )

        AddPrMaintainerChanged val ->
            let
                draft =
                    model.todoAddDraft
            in
            ( { model | todoAddDraft = { draft | maintainer = val } }, Cmd.none )

        AddPrNotesChanged val ->
            let
                draft =
                    model.todoAddDraft
            in
            ( { model | todoAddDraft = { draft | notes = val } }, Cmd.none )

        SubmitAddPr ->
            let
                trimmedPr =
                    String.trim model.todoAddDraft.prInput
            in
            if String.isEmpty trimmedPr then
                ( { model | todoError = Just "Enter a PR number (e.g. #59495) or GitHub PR URL." }, Cmd.none )

            else
                ( { model | todoAddBusy = True, todoError = Nothing }, postAddTodoPr model.todoAddDraft )

        GotAddPr (Ok payload) ->
            let
                remembered =
                    let
                        trimmed =
                            String.trim model.todoAddDraft.claimedBy
                    in
                    if String.isEmpty trimmed then
                        model.claimName

                    else
                        trimmed

                displayed =
                    applyPendingTodoMutations model.todoCardBaseSeq model.todoPendingMutations payload
            in
            ( { model
                | todo = TodoLoaded displayed
                , todoServerPayload = Just payload
                , todoAddOpen = False
                , todoAddBusy = False
                , todoAddDraft = emptyAddPrDraft remembered
                , claimName = remembered
                , todoError = Nothing
              }
            , Cmd.none
            )

        GotAddPr (Err Unauthorized) ->
            ( { model
                | authState = Unauthenticated
                , todo = TodoIdle
                , todoServerPayload = Nothing
                , todoPendingMutations = []
                , todoBaseSeq = 0
                , todoCardBaseSeq = Dict.empty
                , todoAddOpen = False
                , todoAddBusy = False
              }
            , Cmd.none
            )

        GotAddPr (Err (WorkerRestarting _)) ->
            ( { model | todoAddBusy = False, todoError = Just "Aria is redeploying, this usually takes about a minute. Please retry shortly." }, Cmd.none )

        GotAddPr (Err (ServerMessage _ detail)) ->
            ( { model | todoAddBusy = False, todoError = Just detail }, Cmd.none )

        GotAddPr (Err (NetworkProblem detail)) ->
            ( { model | todoAddBusy = False, todoError = Just detail }, Cmd.none )

        NoOp ->
            ( model, Cmd.none )

        GotInsights (Ok payload) ->
            ( { model
                | authState = Authenticated
                , insights = InsightsLoaded payload
                , insightsDays = payload.days
                , insightsHover = Nothing
              }
            , Cmd.none
            )

        GotInsights (Err Unauthorized) ->
            ( { model
                | authState = Unauthenticated
                , insights = InsightsIdle
                , insightsHover = Nothing
                , loginSubmitting = False
              }
            , Cmd.none
            )

        GotInsights (Err (WorkerRestarting retryAfter)) ->
            let
                existing =
                    case model.insights of
                        InsightsRestarting state ->
                            Just state

                        _ ->
                            Nothing
            in
            ( { model
                | authState = Authenticated
                , insights = nextRestartingAfterResponse existing retryAfter InsightsRestarting InsightsFailed
                , insightsHover = Nothing
              }
            , Cmd.none
            )

        GotInsights (Err (ServerMessage _ detail)) ->
            ( { model
                | authState = Authenticated
                , insights = InsightsFailed detail
                , insightsHover = Nothing
              }
            , Cmd.none
            )

        GotInsights (Err (NetworkProblem detail)) ->
            ( { model
                | authState = Authenticated
                , insights = InsightsFailed detail
                , insightsHover = Nothing
              }
            , Cmd.none
            )

        SelectInsightsDays days ->
            ( { model
                | insightsDays = days
                , insights = InsightsLoading
                , insightsHover = Nothing
              }
            , fetchInsights days
            )

        HoverInsights chart idx ->
            ( { model | insightsHover = Just ( chart, idx ) }, Cmd.none )

        ClearHoverInsights ->
            ( { model | insightsHover = Nothing }, Cmd.none )

        GotContributors reqSeq (Ok payload) ->
            if reqSeq /= model.contributorsRequestSeq then
                ( model, Cmd.none )

            else if payload.totalPages > 0 && payload.page > payload.totalPages then
                requestContributors False
                    { model
                        | authState = Authenticated
                        , contributors = ContributorsLoaded payload
                        , contributorsPage = payload.totalPages
                    }

            else
                ( { model
                    | authState = Authenticated
                    , contributors = ContributorsLoaded payload
                    , contributorsPage = payload.page
                    , contributorsRefreshing = False
                  }
                , Cmd.none
                )

        GotContributors reqSeq (Err Unauthorized) ->
            if reqSeq /= model.contributorsRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Unauthenticated
                    , contributors = ContributorsIdle
                    , contributorsRefreshing = False
                    , loginSubmitting = False
                  }
                , Cmd.none
                )

        GotContributors reqSeq (Err (WorkerRestarting retryAfter)) ->
            if reqSeq /= model.contributorsRequestSeq then
                ( model, Cmd.none )

            else
                let
                    existing =
                        case model.contributors of
                            ContributorsRestarting state ->
                                Just state

                            _ ->
                                Nothing
                in
                ( { model
                    | authState = Authenticated
                    , contributors = nextRestartingAfterResponse existing retryAfter ContributorsRestarting ContributorsFailed
                    , contributorsRefreshing = False
                  }
                , Cmd.none
                )

        GotContributors reqSeq (Err (ServerMessage _ detail)) ->
            if reqSeq /= model.contributorsRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , contributors = ContributorsFailed detail
                    , contributorsRefreshing = False
                  }
                , Cmd.none
                )

        GotContributors reqSeq (Err (NetworkProblem detail)) ->
            if reqSeq /= model.contributorsRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , contributors = ContributorsFailed detail
                    , contributorsRefreshing = False
                  }
                , Cmd.none
                )

        ContributorsFilterChanged val ->
            let
                nextSearchSeq =
                    model.contributorsSearchSeq + 1
            in
            ( { model
                | contributorsFilter = val
                , contributorsPage = 1
                , contributorsSearchSeq = nextSearchSeq
                , expandedContributorKey = Nothing
              }
            , Process.sleep 250
                |> Task.perform (\_ -> ContributorsSearchDebounced nextSearchSeq)
            )

        ContributorsSearchDebounced seq ->
            if seq == model.contributorsSearchSeq then
                requestContributors False model

            else
                ( model, Cmd.none )

        ContributorsCardMonthChanged val ->
            ( { model | contributorsCardMonth = val }, Cmd.none )

        ContributorsTierFilterChanged val ->
            requestContributors False
                { model
                    | contributorsTierFilter = val
                    , contributorsPage = 1
                    , expandedContributorKey = Nothing
                }

        ContributorsSourceFilterChanged val ->
            requestContributors False
                { model
                    | contributorsSourceFilter = val
                    , contributorsPage = 1
                    , expandedContributorKey = Nothing
                }

        SelectContributorsLinkFilter linkFilter ->
            requestContributors False
                { model
                    | contributorsLinkFilter = linkFilter
                    , contributorsPage = 1
                    , expandedContributorKey = Nothing
                }

        SelectContributorsRoleFilter roleVal ->
            requestContributors False
                { model
                    | contributorsRoleFilter = roleVal
                    , contributorsPage = 1
                    , expandedContributorKey = Nothing
                }

        SelectContributorsViewMode mode ->
            ( { model | contributorsViewMode = mode, expandedContributorKey = Nothing }, Cmd.none )

        SortContributorsBy field ->
            let
                nextModel =
                    if model.contributorsSortField == field then
                        { model
                            | contributorsSortDesc = not model.contributorsSortDesc
                            , contributorsPage = 1
                            , expandedContributorKey = Nothing
                        }

                    else
                        { model
                            | contributorsSortField = field
                            , contributorsSortDesc = True
                            , contributorsPage = 1
                            , expandedContributorKey = Nothing
                        }
            in
            requestContributors False nextModel

        SelectContributorsPage targetPage ->
            let
                clampedPage =
                    max 1 targetPage
            in
            if clampedPage == model.contributorsPage && model.contributorsRefreshing then
                ( model, Cmd.none )

            else
                requestContributors False
                    { model
                        | contributorsPage = clampedPage
                        , expandedContributorKey = Nothing
                    }

        ToggleExpandContributor key ->
            if model.expandedContributorKey == Just key then
                ( { model | expandedContributorKey = Nothing }, Cmd.none )

            else if String.startsWith "cand:" key then
                ( { model | expandedContributorKey = Just key }, Cmd.none )

            else
                case Dict.get key model.contributorPrs of
                    Just _ ->
                        ( { model | expandedContributorKey = Just key }, Cmd.none )

                    Nothing ->
                        let
                            loadingState =
                                { items = []
                                , total = 0
                                , hasMore = False
                                , loading = True
                                , error = Nothing
                                }
                        in
                        ( { model
                            | expandedContributorKey = Just key
                            , contributorPrs = Dict.insert key loadingState model.contributorPrs
                          }
                        , fetchContributorPrs key 0 False
                        )

        LoadMoreContributorPrs key ->
            let
                existing =
                    Dict.get key model.contributorPrs
                        |> Maybe.withDefault
                            { items = []
                            , total = 0
                            , hasMore = False
                            , loading = False
                            , error = Nothing
                            }

                nextOffset =
                    List.length existing.items
            in
            if existing.loading then
                ( model, Cmd.none )

            else
                ( { model
                    | contributorPrs = Dict.insert key { existing | loading = True, error = Nothing } model.contributorPrs
                  }
                , fetchContributorPrs key nextOffset True
                )

        GotContributorPrs key append (Ok page) ->
            let
                existingItems =
                    if append then
                        Dict.get key model.contributorPrs
                            |> Maybe.map .items
                            |> Maybe.withDefault []

                    else
                        []

                nextState =
                    { items = existingItems ++ page.prs
                    , total = page.total
                    , hasMore = page.hasMore
                    , loading = False
                    , error = Nothing
                    }
            in
            ( { model | contributorPrs = Dict.insert key nextState model.contributorPrs }
            , Cmd.none
            )

        GotContributorPrs key _ (Err err) ->
            let
                existing =
                    Dict.get key model.contributorPrs
                        |> Maybe.withDefault
                            { items = []
                            , total = 0
                            , hasMore = False
                            , loading = False
                            , error = Nothing
                            }

                errMsg =
                    case err of
                        Unauthorized ->
                            "Session expired."

                        WorkerRestarting _ ->
                            "Worker restarting; retry shortly."

                        ServerMessage _ detail ->
                            detail

                        NetworkProblem detail ->
                            detail
            in
            ( { model
                | contributorPrs = Dict.insert key { existing | loading = False, error = Just errMsg } model.contributorPrs
              }
            , Cmd.none
            )

        RestartingTick ->
            let
                ( nextTodo, todoCmd ) =
                    case ( model.tab, model.todo ) of
                        ( Todo, TodoRestarting state ) ->
                            stepRestarting state fetchTodo TodoRestarting TodoFailed

                        _ ->
                            ( model.todo, Cmd.none )

                ( nextInsights, insightsCmd ) =
                    case ( model.tab, model.insights ) of
                        ( Insights, InsightsRestarting state ) ->
                            stepRestarting state (fetchInsights model.insightsDays) InsightsRestarting InsightsFailed

                        _ ->
                            ( model.insights, Cmd.none )

                ( nextContributors, contributorsCmd ) =
                    case ( model.tab, model.contributors ) of
                        ( Contributors, ContributorsRestarting state ) ->
                            stepRestarting state (fetchContributors model model.contributorsRequestSeq) ContributorsRestarting ContributorsFailed

                        _ ->
                            ( model.contributors, Cmd.none )

                ( nextVerified, verifiedCmd ) =
                    case ( model.tab, model.verifiedMembers ) of
                        ( VerifiedMembers, VerifiedMembersRestarting state ) ->
                            stepRestarting state (fetchVerifiedMembers model.verifiedMembersFilter model.verifiedMembersRequestSeq) VerifiedMembersRestarting VerifiedMembersFailed

                        _ ->
                            ( model.verifiedMembers, Cmd.none )

                ( nextVerificationMetrics, verificationMetricsCmd ) =
                    case ( model.tab, model.verificationMetrics ) of
                        ( VerifiedMembers, VerificationMetricsRestarting state ) ->
                            stepRestarting state (fetchVerificationMetrics model.verificationMetricsWindow model.verificationMetricsRequestSeq) VerificationMetricsRestarting VerificationMetricsFailed

                        _ ->
                            ( model.verificationMetrics, Cmd.none )
            in
            ( { model | todo = nextTodo, insights = nextInsights, contributors = nextContributors, verifiedMembers = nextVerified, verificationMetrics = nextVerificationMetrics }
            , Cmd.batch [ todoCmd, insightsCmd, contributorsCmd, verifiedCmd, verificationMetricsCmd ]
            )

        GotVerifiedMembers reqSeq (Ok payload) ->
            if reqSeq /= model.verifiedMembersRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , verifiedMembers = VerifiedMembersLoaded payload
                    , verifiedMembersRefreshing = False
                  }
                , Cmd.none
                )

        GotVerifiedMembers reqSeq (Err Unauthorized) ->
            if reqSeq /= model.verifiedMembersRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Unauthenticated
                    , verifiedMembers = VerifiedMembersIdle
                    , verifiedMembersRefreshing = False
                  }
                , Cmd.none
                )

        GotVerifiedMembers reqSeq (Err (WorkerRestarting retryAfter)) ->
            if reqSeq /= model.verifiedMembersRequestSeq then
                ( model, Cmd.none )

            else
                let
                    existing =
                        case model.verifiedMembers of
                            VerifiedMembersRestarting state ->
                                Just state

                            _ ->
                                Nothing
                in
                ( { model
                    | authState = Authenticated
                    , verifiedMembers = nextRestartingAfterResponse existing retryAfter VerifiedMembersRestarting VerifiedMembersFailed
                    , verifiedMembersRefreshing = False
                  }
                , Cmd.none
                )

        GotVerifiedMembers reqSeq (Err (ServerMessage _ detail)) ->
            if reqSeq /= model.verifiedMembersRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , verifiedMembers = VerifiedMembersFailed detail
                    , verifiedMembersRefreshing = False
                  }
                , Cmd.none
                )

        GotVerifiedMembers reqSeq (Err (NetworkProblem detail)) ->
            if reqSeq /= model.verifiedMembersRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , verifiedMembers = VerifiedMembersFailed detail
                    , verifiedMembersRefreshing = False
                  }
                , Cmd.none
                )

        VerifiedMembersFilterChanged val ->
            let
                nextSearchSeq =
                    model.verifiedMembersSearchSeq + 1
            in
            ( { model | verifiedMembersFilter = val, verifiedMembersSearchSeq = nextSearchSeq }
            , Process.sleep 250
                |> Task.perform (\_ -> VerifiedMembersSearchDebounced nextSearchSeq)
            )

        VerifiedMembersSearchDebounced seq ->
            if seq /= model.verifiedMembersSearchSeq then
                ( model, Cmd.none )

            else
                requestVerifiedMembers False model

        GotVerificationMetrics reqSeq (Ok payload) ->
            if reqSeq /= model.verificationMetricsRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , verificationMetrics = VerificationMetricsLoaded payload
                  }
                , Cmd.none
                )

        GotVerificationMetrics reqSeq (Err Unauthorized) ->
            if reqSeq /= model.verificationMetricsRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Unauthenticated
                    , verificationMetrics = VerificationMetricsIdle
                  }
                , Cmd.none
                )

        GotVerificationMetrics reqSeq (Err (WorkerRestarting retryAfter)) ->
            if reqSeq /= model.verificationMetricsRequestSeq then
                ( model, Cmd.none )

            else
                let
                    existing =
                        case model.verificationMetrics of
                            VerificationMetricsRestarting state ->
                                Just state

                            _ ->
                                Nothing
                in
                ( { model
                    | authState = Authenticated
                    , verificationMetrics = nextRestartingAfterResponse existing retryAfter VerificationMetricsRestarting VerificationMetricsFailed
                  }
                , Cmd.none
                )

        GotVerificationMetrics reqSeq (Err (ServerMessage _ detail)) ->
            if reqSeq /= model.verificationMetricsRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , verificationMetrics = VerificationMetricsFailed detail
                  }
                , Cmd.none
                )

        GotVerificationMetrics reqSeq (Err (NetworkProblem detail)) ->
            if reqSeq /= model.verificationMetricsRequestSeq then
                ( model, Cmd.none )

            else
                ( { model
                    | authState = Authenticated
                    , verificationMetrics = VerificationMetricsFailed detail
                  }
                , Cmd.none
                )

        SelectVerificationMetricsWindow win ->
            requestVerificationMetrics True { model | verificationMetricsWindow = win }


requestVerificationMetrics : Bool -> Model -> ( Model, Cmd Msg )
requestVerificationMetrics showFullLoader model =
    let
        nextSeq =
            model.verificationMetricsRequestSeq + 1

        nextRemote =
            if showFullLoader then
                VerificationMetricsLoading

            else
                case model.verificationMetrics of
                    VerificationMetricsLoaded _ ->
                        model.verificationMetrics

                    _ ->
                        VerificationMetricsLoading

        nextModel =
            { model
                | verificationMetrics = nextRemote
                , verificationMetricsRequestSeq = nextSeq
            }
    in
    ( nextModel, fetchVerificationMetrics nextModel.verificationMetricsWindow nextSeq )


requestVerifiedMembers : Bool -> Model -> ( Model, Cmd Msg )
requestVerifiedMembers showFullLoader model =
    let
        nextSeq =
            model.verifiedMembersRequestSeq + 1

        nextRemote =
            if showFullLoader then
                VerifiedMembersLoading

            else
                case model.verifiedMembers of
                    VerifiedMembersLoaded _ ->
                        model.verifiedMembers

                    _ ->
                        VerifiedMembersLoading

        nextModel =
            { model
                | verifiedMembers = nextRemote
                , verifiedMembersRefreshing = True
                , verifiedMembersRequestSeq = nextSeq
            }
    in
    ( nextModel, fetchVerifiedMembers nextModel.verifiedMembersFilter nextSeq )


requestContributors : Bool -> Model -> ( Model, Cmd Msg )
requestContributors showFullLoader model =
    let
        nextSeq =
            model.contributorsRequestSeq + 1

        nextRemote =
            if showFullLoader then
                ContributorsLoading

            else
                case model.contributors of
                    ContributorsLoaded _ ->
                        model.contributors

                    _ ->
                        ContributorsLoading

        nextModel =
            { model
                | contributors = nextRemote
                , contributorsRefreshing = True
                , contributorsRequestSeq = nextSeq
            }
    in
    ( nextModel, fetchContributors nextModel nextSeq )



-- HTTP


fetchDashboard : String -> String -> Cmd Msg
fetchDashboard startDate endDate =
    let
        query =
            if String.isEmpty startDate || String.isEmpty endDate then
                ""

            else
                "?start=" ++ startDate ++ "&end=" ++ endDate
    in
    Http.request
        { method = "GET"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/dashboard" ++ query
        , body = Http.emptyBody
        , expect = expectApiJson GotDashboard dashboardDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


postLogin : String -> Cmd Msg
postLogin password =
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/auth/login"
        , body = Http.jsonBody (Encode.object [ ( "password", Encode.string password ) ])
        , expect = expectApiJson GotLogin (Decode.field "authenticated" Decode.bool)
        , timeout = Just 15000
        , tracker = Nothing
        }


fetchTodo : Cmd Msg
fetchTodo =
    Http.request
        { method = "GET"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/todo"
        , body = Http.emptyBody
        , expect = expectApiJson GotTodo todoDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


fetchInsights : Int -> Cmd Msg
fetchInsights days =
    Http.request
        { method = "GET"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/insights?days=" ++ String.fromInt days
        , body = Http.emptyBody
        , expect = expectApiJson GotInsights insightsDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


contributorSortQueryValue : ContributorSortField -> String
contributorSortQueryValue field =
    case field of
        SortMergedPrs ->
            "merged_prs"

        SortActivity30d ->
            "contributions_30d"

        SortLastContribution ->
            "last_contribution"

        SortConfidence ->
            "confidence"

        SortTier ->
            "tier"

        SortDiscordName ->
            "discord_name"

        SortGithubLogin ->
            "github_login"


contributorLinkQueryValue : ContributorsLinkFilter -> String
contributorLinkQueryValue linkFilter =
    case linkFilter of
        LinkAll ->
            ""

        LinkDiscordMapped ->
            "discord_mapped"

        LinkGithubOnly ->
            "github_only"


fetchVerifiedMembers : String -> Int -> Cmd Msg
fetchVerifiedMembers filterQuery reqSeq =
    let
        trimmed =
            String.trim filterQuery

        url =
            if String.isEmpty trimmed then
                "/api/verified-members?limit=500"

            else
                "/api/verified-members?limit=500&q=" ++ encodeQueryKey trimmed
    in
    Http.request
        { method = "GET"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = url
        , body = Http.emptyBody
        , expect = expectApiJson (GotVerifiedMembers reqSeq) verifiedMembersDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


verificationMetricsWindowParam : VerificationMetricsWindow -> String
verificationMetricsWindowParam win =
    case win of
        VerifyWindow7d ->
            "7"

        VerifyWindow30d ->
            "30"

        VerifyWindowAll ->
            "all"


fetchVerificationMetrics : VerificationMetricsWindow -> Int -> Cmd Msg
fetchVerificationMetrics win reqSeq =
    Http.request
        { method = "GET"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/verification-metrics?days=" ++ verificationMetricsWindowParam win
        , body = Http.emptyBody
        , expect = expectApiJson (GotVerificationMetrics reqSeq) verificationMetricsDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


fetchContributors : Model -> Int -> Cmd Msg
fetchContributors model reqSeq =
    let
        orderVal =
            if model.contributorsSortDesc then
                "desc"

            else
                "asc"

        baseParams =
            [ "page=" ++ String.fromInt (max 1 model.contributorsPage)
            , "page_size=" ++ String.fromInt model.contributorsPageSize
            , "sort=" ++ contributorSortQueryValue model.contributorsSortField
            , "order=" ++ orderVal
            ]

        optionalParams =
            [ ( "role", String.trim model.contributorsRoleFilter )
            , ( "tier", String.trim model.contributorsTierFilter )
            , ( "source", String.trim model.contributorsSourceFilter )
            , ( "link", contributorLinkQueryValue model.contributorsLinkFilter )
            , ( "q", String.trim model.contributorsFilter )
            ]
                |> List.filterMap
                    (\( k, v ) ->
                        if String.isEmpty v then
                            Nothing

                        else
                            Just (k ++ "=" ++ encodeQueryKey v)
                    )

        url =
            "/api/contributors?" ++ String.join "&" (baseParams ++ optionalParams)
    in
    Http.request
        { method = "GET"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = url
        , body = Http.emptyBody
        , expect = expectApiJson (GotContributors reqSeq) contributorsDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


encodeQueryKey : String -> String
encodeQueryKey raw =
    raw
        |> String.replace "%" "%25"
        |> String.replace ":" "%3A"
        |> String.replace "/" "%2F"
        |> String.replace "?" "%3F"
        |> String.replace "&" "%26"
        |> String.replace "#" "%23"
        |> String.replace "+" "%2B"
        |> String.replace "=" "%3D"
        |> String.replace " " "%20"


fetchContributorPrs : String -> Int -> Bool -> Cmd Msg
fetchContributorPrs contributorKey offset append =
    Http.request
        { method = "GET"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url =
            "/api/contributors/prs?key="
                ++ encodeQueryKey contributorKey
                ++ "&limit=10&offset="
                ++ String.fromInt offset
        , body = Http.emptyBody
        , expect = expectApiJson (GotContributorPrs contributorKey append) contributorPrsPageDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


postClaim : Int -> Int -> String -> Cmd Msg
postClaim reqSeq number claimedBy =
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/todo/claim"
        , body =
            Http.jsonBody
                (Encode.object
                    [ ( "number", Encode.int number )
                    , ( "claimed_by", Encode.string claimedBy )
                    ]
                )
        , expect = expectApiJson (GotClaim reqSeq) todoDecoder
        , timeout = Just 20000
        , tracker = Nothing
        }


postRelease : Int -> Int -> Cmd Msg
postRelease reqSeq number =
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/todo/release"
        , body = Http.jsonBody (Encode.object [ ( "number", Encode.int number ) ])
        , expect = expectApiJson (GotClaim reqSeq) todoDecoder
        , timeout = Just 20000
        , tracker = Nothing
        }


postMoveTodoStage : Int -> Int -> String -> Maybe String -> Cmd Msg
postMoveTodoStage reqSeq number stage maybeClaimedBy =
    let
        fields =
            [ ( "number", Encode.int number )
            , ( "stage", Encode.string stage )
            ]
                ++ (case maybeClaimedBy of
                        Just name ->
                            [ ( "claimed_by", Encode.string name ) ]

                        Nothing ->
                            []
                   )
    in
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/todo/card"
        , body = Http.jsonBody (Encode.object fields)
        , expect = expectApiJson (GotTodoCardUpdate reqSeq) todoDecoder
        , timeout = Just 20000
        , tracker = Nothing
        }


postUpdateTodoCard : Int -> TodoCardDraft -> Cmd Msg
postUpdateTodoCard reqSeq draft =
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/todo/card"
        , body =
            Http.jsonBody
                (Encode.object
                    [ ( "number", Encode.int draft.number )
                    , ( "stage", Encode.string draft.stage )
                    , ( "claimed_by", Encode.string (String.trim draft.claimedBy) )
                    , ( "maintainer", Encode.string (String.trim draft.maintainer) )
                    , ( "notes", Encode.string draft.notes )
                    ]
                )
        , expect = expectApiJson (GotTodoCardUpdate reqSeq) todoDecoder
        , timeout = Just 20000
        , tracker = Nothing
        }


postAddTodoPr : AddPrDraft -> Cmd Msg
postAddTodoPr draft =
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/todo/add"
        , body =
            Http.jsonBody
                (Encode.object
                    [ ( "pr", Encode.string (String.trim draft.prInput) )
                    , ( "stage", Encode.string draft.stage )
                    , ( "claimed_by", Encode.string (String.trim draft.claimedBy) )
                    , ( "maintainer", Encode.string (String.trim draft.maintainer) )
                    , ( "notes", Encode.string draft.notes )
                    ]
                )
        , expect = expectApiJson GotAddPr todoDecoder
        , timeout = Just 25000
        , tracker = Nothing
        }


postLogout : Cmd Msg
postLogout =
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Requested-With" "ElmDashboard" ]
        , url = "/api/auth/logout"
        , body = Http.emptyBody
        , expect = Http.expectWhatever GotLogout
        , timeout = Just 10000
        , tracker = Nothing
        }


workerRestartingDecoder : Decoder Int
workerRestartingDecoder =
    Decode.field "status" Decode.string
        |> Decode.andThen
            (\status ->
                if status == "worker_restarting" then
                    Decode.oneOf
                        [ Decode.field "retry_after" Decode.int
                        , Decode.succeed defaultRestartRetrySeconds
                        ]

                else
                    Decode.fail "not worker_restarting"
            )


expectApiJson : (Result ApiError a -> msg) -> Decoder a -> Http.Expect msg
expectApiJson toMsg decoder =
    Http.expectStringResponse toMsg <|
        \response ->
            case response of
                Http.BadUrl_ url ->
                    Err (NetworkProblem ("Invalid request URL: " ++ url))

                Http.Timeout_ ->
                    Err (NetworkProblem "Request timed out while contacting the server.")

                Http.NetworkError_ ->
                    Err (NetworkProblem "Network error while contacting the server.")

                Http.BadStatus_ metadata body ->
                    if metadata.statusCode == 401 then
                        Err Unauthorized

                    else
                        case Decode.decodeString workerRestartingDecoder body of
                            Ok retryAfter ->
                                Err (WorkerRestarting (clamp 1 60 retryAfter))

                            Err _ ->
                                let
                                    detail =
                                        case Decode.decodeString (Decode.field "detail" Decode.string) body of
                                            Ok msg ->
                                                msg

                                            Err _ ->
                                                "Server returned HTTP " ++ String.fromInt metadata.statusCode
                                in
                                Err (ServerMessage metadata.statusCode detail)

                Http.GoodStatus_ _ body ->
                    case Decode.decodeString workerRestartingDecoder body of
                        Ok retryAfter ->
                            Err (WorkerRestarting (clamp 1 60 retryAfter))

                        Err _ ->
                            case Decode.decodeString decoder body of
                                Ok decoded ->
                                    Ok decoded

                                Err err ->
                                    Err (NetworkProblem ("Failed to decode response: " ++ Decode.errorToString err))



-- DECODERS


dashboardDecoder : Decoder DashboardData
dashboardDecoder =
    Decode.succeed DashboardData
        |> andMap (Decode.field "range" dateRangeDecoder)
        |> andMap (Decode.field "repository" Decode.string)
        |> andMap (Decode.field "service_name" Decode.string)
        |> andMap (Decode.field "summary" summaryDecoder)
        |> andMap (Decode.field "daily_spend" (Decode.list dailySpendDecoder))
        |> andMap (Decode.field "cost_per_pr" (Decode.list prCostDecoder))
        |> andMap
            (Decode.oneOf
                [ Decode.field "eval_cost_per_pr" (Decode.list evalPrCostDecoder)
                , Decode.succeed []
                ]
            )
        |> andMap (Decode.field "recent_reviews" (Decode.list recentReviewDecoder))
        |> andMap (Decode.field "dataset" datasetDecoder)


dateRangeDecoder : Decoder DateRange
dateRangeDecoder =
    Decode.map3 DateRange
        (Decode.field "start" Decode.string)
        (Decode.field "end" Decode.string)
        (Decode.field "preset" Decode.string)


summaryDecoder : Decoder Summary
summaryDecoder =
    Decode.succeed Summary
        |> andMap (Decode.field "total_spend_usd" Decode.float)
        |> andMap (Decode.field "attributed_spend_usd" Decode.float)
        |> andMap (Decode.field "unattributed_spend_usd" Decode.float)
        |> andMap (Decode.field "review_count" Decode.int)
        |> andMap (Decode.field "unique_prs_reviewed" Decode.int)
        |> andMap (Decode.field "avg_cost_per_review_usd" Decode.float)
        |> andMap (Decode.field "success_count" Decode.int)
        |> andMap (Decode.field "error_count" Decode.int)
        |> andMap (Decode.field "success_rate_pct" Decode.float)
        |> andMap (Decode.field "error_rate_pct" Decode.float)
        |> andMap (Decode.field "avg_duration_ms" Decode.float)
        |> andMap (Decode.oneOf [ Decode.field "eval_run_count" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "eval_spend_usd" Decode.float, Decode.succeed 0.0 ])
        |> andMap (Decode.oneOf [ Decode.field "eval_unique_prs" Decode.int, Decode.succeed 0 ])


dailySpendDecoder : Decoder DailySpend
dailySpendDecoder =
    Decode.map4 DailySpend
        (Decode.field "date" Decode.string)
        (Decode.field "spend_usd" Decode.float)
        (Decode.field "review_count" Decode.int)
        (Decode.field "cost_spans" Decode.int)


prCostDecoder : Decoder PrCostRow
prCostDecoder =
    Decode.succeed PrCostRow
        |> andMap (Decode.field "pr_number" Decode.int)
        |> andMap (Decode.field "pr_url" Decode.string)
        |> andMap (Decode.field "review_count" Decode.int)
        |> andMap (Decode.field "attributed_cost_usd" Decode.float)
        |> andMap (Decode.field "attributed_reviews" Decode.int)
        |> andMap (Decode.field "error_count" Decode.int)
        |> andMap (Decode.oneOf [ Decode.field "eval_run_count" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "eval_cost_usd" Decode.float, Decode.succeed 0.0 ])
        |> andMap (Decode.field "models" (Decode.list Decode.string))
        |> andMap (Decode.field "last_reviewed_at" Decode.string)


evalPrCostDecoder : Decoder EvalPrCostRow
evalPrCostDecoder =
    Decode.map8 EvalPrCostRow
        (Decode.field "pr_number" Decode.int)
        (Decode.field "pr_url" Decode.string)
        (Decode.field "eval_run_count" Decode.int)
        (Decode.field "attributed_cost_usd" Decode.float)
        (Decode.field "attributed_runs" Decode.int)
        (Decode.field "error_count" Decode.int)
        (Decode.field "models" (Decode.list Decode.string))
        (Decode.field "last_run_at" Decode.string)


recentReviewDecoder : Decoder RecentReview
recentReviewDecoder =
    Decode.succeed RecentReview
        |> andMap (Decode.field "trace_id" Decode.string)
        |> andMap (Decode.field "pr_number" (Decode.nullable Decode.int))
        |> andMap (Decode.field "pr_url" Decode.string)
        |> andMap (Decode.field "timestamp" Decode.string)
        |> andMap (Decode.field "cost_usd" (Decode.nullable Decode.float))
        |> andMap (Decode.field "cost_attributed" Decode.bool)
        |> andMap (Decode.field "model" Decode.string)
        |> andMap (Decode.field "duration_ms" Decode.float)
        |> andMap (Decode.field "status" Decode.string)
        |> andMap (Decode.field "verdict" Decode.string)
        |> andMap (Decode.field "error_message" Decode.string)


kindCountsDecoder : Decoder KindCounts
kindCountsDecoder =
    Decode.map5 KindCounts
        (Decode.field "pr_review" Decode.int)
        (Decode.field "recheck" Decode.int)
        (Decode.field "followup" Decode.int)
        (Decode.field "planner" Decode.int)
        (Decode.field "other" Decode.int)


datasetCaseDecoder : Decoder DatasetCase
datasetCaseDecoder =
    Decode.succeed DatasetCase
        |> andMap (Decode.field "case_id" Decode.string)
        |> andMap
            (Decode.oneOf
                [ Decode.field "short_id" Decode.string
                , Decode.field "case_id" (Decode.map shortCaseId Decode.string)
                ]
            )
        |> andMap (Decode.field "pr_number" (Decode.nullable Decode.int))
        |> andMap (Decode.field "pr_url" Decode.string)
        |> andMap (Decode.field "kind" Decode.string)
        |> andMap (Decode.field "source" Decode.string)
        |> andMap (Decode.field "is_feedback" Decode.bool)
        |> andMap (Decode.field "polarity" Decode.string)
        |> andMap (Decode.field "summary" Decode.string)
        |> andMap (Decode.field "expected_preview" Decode.string)


datasetDecoder : Decoder DatasetStats
datasetDecoder =
    Decode.succeed DatasetStats
        |> andMap (Decode.field "available" Decode.bool)
        |> andMap (Decode.field "error" Decode.string)
        |> andMap (Decode.field "dataset_id" Decode.string)
        |> andMap (Decode.field "dataset_name" Decode.string)
        |> andMap (Decode.field "revision" Decode.int)
        |> andMap (Decode.field "case_count" Decode.int)
        |> andMap (Decode.field "feedback_case_count" Decode.int)
        |> andMap (Decode.field "seed_case_count" Decode.int)
        |> andMap (Decode.field "positive_feedback_count" Decode.int)
        |> andMap (Decode.field "negative_feedback_count" Decode.int)
        |> andMap (Decode.field "unlabeled_feedback_count" Decode.int)
        |> andMap (Decode.field "approval_rate_pct" (Decode.nullable Decode.float))
        |> andMap (Decode.field "kind_counts" kindCountsDecoder)
        |> andMap (Decode.field "recent_cases" (Decode.list datasetCaseDecoder))


optionalString : String -> Decoder String
optionalString fieldName =
    Decode.oneOf
        [ Decode.field fieldName Decode.string
        , Decode.succeed ""
        ]


todoStageCountsDecoder : Decoder TodoStageCounts
todoStageCountsDecoder =
    Decode.oneOf
        [ Decode.field "stage_counts"
            (Decode.map4 TodoStageCounts
                (Decode.oneOf [ Decode.field "to_test" Decode.int, Decode.succeed 0 ])
                (Decode.oneOf [ Decode.field "testing" Decode.int, Decode.succeed 0 ])
                (Decode.oneOf [ Decode.field "ready_for_maintainer" Decode.int, Decode.succeed 0 ])
                (Decode.oneOf [ Decode.field "done" Decode.int, Decode.succeed 0 ])
            )
        , Decode.succeed (TodoStageCounts 0 0 0 0)
        ]


todoDecoder : Decoder TodoPayload
todoDecoder =
    Decode.succeed TodoPayload
        |> andMap (Decode.field "available" Decode.bool)
        |> andMap (Decode.field "repository" Decode.string)
        |> andMap (Decode.field "detail" Decode.string)
        |> andMap (Decode.field "total" Decode.int)
        |> andMap (Decode.field "unclaimed" Decode.int)
        |> andMap (Decode.field "open_count" Decode.int)
        |> andMap todoStageCountsDecoder
        |> andMap (Decode.oneOf [ Decode.field "known_people" (Decode.list Decode.string), Decode.succeed [] ])
        |> andMap (Decode.field "items" (Decode.list todoItemDecoder))


todoItemDecoder : Decoder TodoItem
todoItemDecoder =
    Decode.succeed TodoItem
        |> andMap (Decode.field "pr_number" Decode.int)
        |> andMap (Decode.field "title" Decode.string)
        |> andMap (Decode.field "pr_url" Decode.string)
        |> andMap (Decode.field "status" Decode.string)
        |> andMap (Decode.oneOf [ Decode.field "stage" Decode.string, Decode.succeed "to_test" ])
        |> andMap (Decode.field "age" Decode.string)
        |> andMap (Decode.field "shared_at" Decode.string)
        |> andMap (Decode.field "github_login" Decode.string)
        |> andMap (Decode.field "github_url" Decode.string)
        |> andMap (Decode.field "avatar_url" Decode.string)
        |> andMap (Decode.field "discord_id" Decode.string)
        |> andMap (optionalString "discord_url")
        |> andMap (Decode.field "claimed_by" Decode.string)
        |> andMap (Decode.field "claimed_at" Decode.string)
        |> andMap (optionalString "maintainer")
        |> andMap (optionalString "notes")
        |> andMap (optionalString "card_source")
        |> andMap (optionalString "updated_at")


insightsDecoder : Decoder InsightsPayload
insightsDecoder =
    Decode.succeed InsightsPayload
        |> andMap (Decode.field "available" Decode.bool)
        |> andMap (Decode.field "guild_id" Decode.string)
        |> andMap (Decode.field "guild_name" Decode.string)
        |> andMap (Decode.field "days" Decode.int)
        |> andMap (Decode.field "start_date" Decode.string)
        |> andMap (Decode.field "end_date" Decode.string)
        |> andMap (Decode.field "detail" Decode.string)
        |> andMap (Decode.field "metrics" insightsMetricsDecoder)
        |> andMap (Decode.field "warnings" (Decode.list Decode.string))
        |> andMap (Decode.field "totals" insightsTotalsDecoder)
        |> andMap (Decode.field "daily" (Decode.list insightsDailyDecoder))
        |> andMap (Decode.field "top_channels" (Decode.list insightsChannelDecoder))


insightsMetricsDecoder : Decoder InsightsMetrics
insightsMetricsDecoder =
    Decode.map6 InsightsMetrics
        (Decode.field "member_count" Decode.string)
        (Decode.field "member_joins" Decode.string)
        (Decode.field "member_leaves" Decode.string)
        (Decode.field "messages" Decode.string)
        (Decode.field "active_members" Decode.string)
        (Decode.field "top_channels" Decode.string)


emptyRoleCounts : ContributorsRoleCounts
emptyRoleCounts =
    { contributor = 0
    , ossChampion = 0
    , agentBuilder = 0
    , providerWizard = 0
    }


contributorsRoleCountsDecoder : Decoder ContributorsRoleCounts
contributorsRoleCountsDecoder =
    Decode.map4 ContributorsRoleCounts
        (Decode.oneOf [ Decode.field "contributor" Decode.int, Decode.succeed 0 ])
        (Decode.oneOf [ Decode.field "oss_champion" Decode.int, Decode.succeed 0 ])
        (Decode.oneOf [ Decode.field "agent_builder" Decode.int, Decode.succeed 0 ])
        (Decode.oneOf [ Decode.field "provider_wizard" Decode.int, Decode.succeed 0 ])


verifiedMembersDecoder : Decoder VerifiedMembersPayload
verifiedMembersDecoder =
    Decode.succeed VerifiedMembersPayload
        |> andMap (Decode.field "available" Decode.bool)
        |> andMap (optionalString "detail")
        |> andMap (Decode.oneOf [ Decode.field "total" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "filtered_total" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.field "summary" verifiedMembersSummaryDecoder)
        |> andMap (Decode.oneOf [ Decode.field "limit" Decode.int, Decode.succeed 500 ])
        |> andMap (Decode.oneOf [ Decode.field "offset" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "has_more" Decode.bool, Decode.succeed False ])
        |> andMap (Decode.field "members" (Decode.list verifiedMemberRowDecoder))


verifiedMembersSummaryDecoder : Decoder VerifiedMembersSummary
verifiedMembersSummaryDecoder =
    Decode.map4 VerifiedMembersSummary
        (Decode.oneOf [ Decode.field "total" Decode.int, Decode.succeed 0 ])
        (Decode.oneOf [ Decode.field "email_verified" Decode.int, Decode.succeed 0 ])
        (Decode.oneOf [ Decode.field "role_assigned" Decode.int, Decode.succeed 0 ])
        (Decode.oneOf [ Decode.field "github_linked" Decode.int, Decode.succeed 0 ])


verifiedMemberRowDecoder : Decoder VerifiedMemberRow
verifiedMemberRowDecoder =
    Decode.succeed VerifiedMemberRow
        |> andMap (optionalString "discord_user_id")
        |> andMap (optionalString "discord_username")
        |> andMap (optionalString "discord_global_name")
        |> andMap (optionalString "email")
        |> andMap (Decode.oneOf [ Decode.field "email_verified" Decode.bool, Decode.succeed False ])
        |> andMap (optionalString "github_login")
        |> andMap (optionalString "github_url")
        |> andMap (optionalString "guild_id")
        |> andMap (optionalString "role_assigned_at")
        |> andMap (optionalString "verified_at")
        |> andMap (optionalString "updated_at")


verificationMetricsDecoder : Decoder VerificationMetricsPayload
verificationMetricsDecoder =
    Decode.succeed VerificationMetricsPayload
        |> andMap (Decode.oneOf [ Decode.field "available" Decode.bool, Decode.succeed True ])
        |> andMap (optionalString "detail")
        |> andMap (optionalString "guild_id")
        |> andMap (optionalString "window")
        |> andMap (optionalString "start_date")
        |> andMap (optionalString "end_date")
        |> andMap (Decode.oneOf [ Decode.field "members_intent" Decode.bool, Decode.succeed False ])
        |> andMap (Decode.field "summary" verificationFunnelSummaryDecoder)
        |> andMap (Decode.field "derived" verificationFunnelDerivedDecoder)
        |> andMap (Decode.field "by_day" (Decode.list verificationFunnelDayDecoder))


verificationFunnelSummaryDecoder : Decoder VerificationFunnelSummary
verificationFunnelSummaryDecoder =
    Decode.succeed VerificationFunnelSummary
        |> andMap (Decode.oneOf [ Decode.field "joined" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verify_started" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verify_denied" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verify_error" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verified" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "left_before_verifying" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "still_unverified" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verified_outside_cohort" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verified_before_tracking" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verified_from_earlier_cohort" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "untracked_clicks" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "unattributed_clicks" Decode.int, Decode.succeed 0 ])


verificationFunnelDerivedDecoder : Decoder VerificationFunnelDerived
verificationFunnelDerivedDecoder =
    Decode.map4 VerificationFunnelDerived
        (Decode.oneOf [ Decode.field "join_to_verify_rate" (Decode.nullable Decode.float), Decode.succeed Nothing ])
        (Decode.oneOf [ Decode.field "click_to_verify_rate" (Decode.nullable Decode.float), Decode.succeed Nothing ])
        (Decode.oneOf [ Decode.field "bounce_rate" (Decode.nullable Decode.float), Decode.succeed Nothing ])
        (Decode.oneOf [ Decode.field "median_time_to_verify_seconds" (Decode.nullable Decode.float), Decode.succeed Nothing ])


verificationFunnelDayDecoder : Decoder VerificationFunnelDay
verificationFunnelDayDecoder =
    Decode.succeed VerificationFunnelDay
        |> andMap (optionalString "date")
        |> andMap (Decode.oneOf [ Decode.field "joined" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verify_started" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verified" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "left_before_verifying" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "still_unverified" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verify_denied" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verify_error" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "verified_outside_cohort" Decode.int, Decode.succeed 0 ])


contributorsDecoder : Decoder ContributorsPayload
contributorsDecoder =
    Decode.succeed ContributorsPayload
        |> andMap (Decode.field "available" Decode.bool)
        |> andMap (Decode.field "repository" Decode.string)
        |> andMap (Decode.field "detail" Decode.string)
        |> andMap (Decode.field "summary" contributorsSummaryDecoder)
        |> andMap (Decode.oneOf [ Decode.field "total" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "page" Decode.int, Decode.succeed 1 ])
        |> andMap (Decode.oneOf [ Decode.field "page_size" Decode.int, Decode.succeed defaultContributorsPageSize ])
        |> andMap (Decode.oneOf [ Decode.field "total_pages" Decode.int, Decode.succeed 0 ])
        |> andMap (Decode.oneOf [ Decode.field "has_more" Decode.bool, Decode.succeed False ])
        |> andMap (Decode.field "contributors" (Decode.list contributorRowDecoder))
        |> andMap (Decode.field "candidates" (Decode.list contributorCandidateDecoder))


contributorsSummaryDecoder : Decoder ContributorsSummary
contributorsSummaryDecoder =
    Decode.succeed ContributorsSummary
        |> andMap (Decode.field "total" Decode.int)
        |> andMap (Decode.field "mapped" Decode.int)
        |> andMap (Decode.field "active_30d" Decode.int)
        |> andMap (Decode.field "low_confidence_candidates" Decode.int)
        |> andMap (Decode.oneOf [ Decode.field "by_role" contributorsRoleCountsDecoder, Decode.succeed emptyRoleCounts ])


contributorEvidenceDecoder : Decoder ContributorEvidence
contributorEvidenceDecoder =
    Decode.succeed ContributorEvidence
        |> andMap (Decode.field "signal" Decode.string)
        |> andMap (Decode.oneOf [ Decode.field "description" Decode.string, Decode.succeed "" ])
        |> andMap (Decode.field "score" Decode.float)
        |> andMap (Decode.field "depth" Decode.int)
        |> andMap (Decode.field "path" (Decode.list Decode.string))
        |> andMap (Decode.field "url" Decode.string)
        |> andMap (Decode.oneOf [ Decode.field "message_url" Decode.string, Decode.succeed "" ])
        |> andMap (Decode.field "snippet" Decode.string)
        |> andMap (Decode.field "modifiers" (Decode.list Decode.string))


contributorMetricsDecoder : Decoder ContributorMetrics
contributorMetricsDecoder =
    Decode.succeed ContributorMetrics
        |> andMap (Decode.field "merged_prs" Decode.int)
        |> andMap (Decode.field "open_prs" Decode.int)
        |> andMap (Decode.field "closed_unmerged_prs" Decode.int)
        |> andMap (Decode.field "issues_opened" Decode.int)
        |> andMap (Decode.field "reviews_comments" Decode.int)
        |> andMap (Decode.field "first_contribution_at" Decode.string)
        |> andMap (Decode.field "last_contribution_at" Decode.string)
        |> andMap (Decode.field "contributions_30d" Decode.int)
        |> andMap (Decode.field "contributions_90d" Decode.int)
        |> andMap (Decode.field "discord_messages_30d" Decode.int)
        |> andMap (Decode.field "discord_messages_90d" Decode.int)
        |> andMap (Decode.field "discord_active_days_30d" Decode.int)
        |> andMap (Decode.field "discord_active_days_90d" Decode.int)
        |> andMap (Decode.field "aria_reviewed_prs" Decode.int)
        |> andMap (Decode.field "coauthored_prs" Decode.int)
        |> andMap (Decode.field "merge_rate" Decode.float)
        |> andMap (Decode.field "earned_roles" (Decode.list Decode.string))
        |> andMap (Decode.field "activity_tier" Decode.string)
        |> andMap (Decode.field "refreshed_at" Decode.string)


contributorRowDecoder : Decoder ContributorRow
contributorRowDecoder =
    Decode.succeed ContributorRow
        |> andMap (Decode.field "contributor_key" Decode.string)
        |> andMap (Decode.field "discord_user_id" (Decode.nullable Decode.string))
        |> andMap (Decode.field "discord_username" Decode.string)
        |> andMap (Decode.field "discord_display_name" Decode.string)
        |> andMap (Decode.oneOf [ Decode.field "discord_left_server" Decode.bool, Decode.succeed False ])
        |> andMap (Decode.field "github_login" (Decode.nullable Decode.string))
        |> andMap (Decode.field "github_id" (Decode.nullable Decode.int))
        |> andMap (Decode.field "github_url" Decode.string)
        |> andMap (Decode.field "mapping_source" Decode.string)
        |> andMap (Decode.field "confidence" Decode.float)
        |> andMap (Decode.field "evidence" (Decode.list contributorEvidenceDecoder))
        |> andMap (Decode.oneOf [ Decode.field "is_maintainer_or_staff" Decode.bool, Decode.succeed False ])
        |> andMap (Decode.field "first_seen" Decode.string)
        |> andMap (Decode.field "last_seen" Decode.string)
        |> andMap (Decode.field "updated_at" Decode.string)
        |> andMap (Decode.field "metrics" contributorMetricsDecoder)


contributorPrItemDecoder : Decoder ContributorPrItem
contributorPrItemDecoder =
    Decode.succeed ContributorPrItem
        |> andMap (Decode.field "pr_number" Decode.int)
        |> andMap (Decode.field "role" Decode.string)
        |> andMap (Decode.field "title" Decode.string)
        |> andMap (Decode.field "state" Decode.string)
        |> andMap (Decode.field "created_at" Decode.string)
        |> andMap (Decode.field "merged_at" Decode.string)
        |> andMap (Decode.field "url" Decode.string)


contributorPrsPageDecoder : Decoder ContributorPrsPage
contributorPrsPageDecoder =
    Decode.succeed ContributorPrsPage
        |> andMap (Decode.field "contributor_key" Decode.string)
        |> andMap (Decode.field "total" Decode.int)
        |> andMap (Decode.field "offset" Decode.int)
        |> andMap (Decode.field "has_more" Decode.bool)
        |> andMap (Decode.field "prs" (Decode.list contributorPrItemDecoder))


contributorCandidateDecoder : Decoder ContributorCandidate
contributorCandidateDecoder =
    Decode.succeed ContributorCandidate
        |> andMap (Decode.field "discord_user_id" Decode.string)
        |> andMap (Decode.field "discord_username" Decode.string)
        |> andMap (Decode.field "discord_display_name" Decode.string)
        |> andMap (Decode.oneOf [ Decode.field "discord_left_server" Decode.bool, Decode.succeed False ])
        |> andMap (Decode.field "github_login" Decode.string)
        |> andMap (Decode.field "github_id" (Decode.nullable Decode.int))
        |> andMap (Decode.field "github_url" Decode.string)
        |> andMap (Decode.field "score" Decode.float)
        |> andMap (Decode.field "status" Decode.string)
        |> andMap (Decode.field "evidence" (Decode.list contributorEvidenceDecoder))
        |> andMap (Decode.field "updated_at" Decode.string)


insightsTotalsDecoder : Decoder InsightsTotals
insightsTotalsDecoder =
    Decode.succeed InsightsTotals
        |> andMap (Decode.field "latest_member_count" (Decode.nullable Decode.int))
        |> andMap (Decode.field "member_count_change" (Decode.nullable Decode.int))
        |> andMap (Decode.field "joins" (Decode.nullable Decode.int))
        |> andMap (Decode.field "leaves" (Decode.nullable Decode.int))
        |> andMap (Decode.field "net_members" (Decode.nullable Decode.int))
        |> andMap (Decode.field "messages" (Decode.nullable Decode.int))
        |> andMap (Decode.field "unique_active_members" (Decode.nullable Decode.int))
        |> andMap (Decode.field "avg_daily_active_members" (Decode.nullable Decode.float))
        |> andMap (Decode.field "peak_daily_active_members" (Decode.nullable Decode.int))
        |> andMap (Decode.field "avg_daily_messages" (Decode.nullable Decode.float))


insightsDailyDecoder : Decoder InsightsDailyPoint
insightsDailyDecoder =
    Decode.map6 InsightsDailyPoint
        (Decode.field "date" Decode.string)
        (Decode.field "member_count" (Decode.nullable Decode.int))
        (Decode.field "joins" (Decode.nullable Decode.int))
        (Decode.field "leaves" (Decode.nullable Decode.int))
        (Decode.field "messages" (Decode.nullable Decode.int))
        (Decode.field "active_members" (Decode.nullable Decode.int))


insightsChannelDecoder : Decoder InsightsChannelRow
insightsChannelDecoder =
    Decode.map4 InsightsChannelRow
        (Decode.field "channel_id" Decode.string)
        (Decode.field "channel_name" Decode.string)
        (Decode.field "messages" Decode.int)
        (Decode.field "share_pct" Decode.float)


andMap : Decoder a -> Decoder (a -> b) -> Decoder b
andMap =
    Decode.map2 (|>)



-- VIEW


view : Model -> Html Msg
view model =
    case model.authState of
        CheckingAuth ->
            div [ class "login-shell" ]
                [ div [ class "login-card" ]
                    [ viewLoginLogo
                    , span [ class "login-badge" ] [ text "Aria Dashboard" ]
                    , h1 [ class "login-title" ] [ text "Connecting..." ]
                    , p [ class "login-desc" ] [ text "Checking session and loading PR review telemetry." ]
                    ]
                ]

        Unauthenticated ->
            viewLogin model

        Authenticated ->
            viewDashboardShell model


viewLogin : Model -> Html Msg
viewLogin model =
    div [ class "login-shell" ]
        [ div [ class "login-card" ]
            [ viewLoginLogo
            , span [ class "login-badge" ] [ text "Aria · LiteLLM Bot" ]
            , h1 [ class "login-title" ] [ text "PR Reviews Dashboard" ]
            , p [ class "login-desc" ]
                [ text "Sign in with the dashboard password to inspect spend, reliability, and review feedback." ]
            , case model.loginError of
                Just errMsg ->
                    div [ class "banner banner-error" ] [ text errMsg ]

                Nothing ->
                    text ""
            , form [ onSubmit SubmitLogin ]
                [ label [ class "field-label", for "dashboard-password" ] [ text "Dashboard password" ]
                , input
                    [ id "dashboard-password"
                    , class "text-input"
                    , type_ "password"
                    , attribute "autocomplete" "current-password"
                    , placeholder "Enter password"
                    , value model.passwordInput
                    , onInput PasswordChanged
                    ]
                    []
                , button
                    [ class "btn btn-primary btn-full"
                    , type_ "submit"
                    , disabled model.loginSubmitting
                    ]
                    [ text
                        (if model.loginSubmitting then
                            "Signing in..."

                         else
                            "Sign in"
                        )
                    ]
                ]
            , viewTrainAccent
            ]
        ]


viewLoginLogo : Html Msg
viewLoginLogo =
    img [ class "login-logo", Html.Attributes.src "/logo.png", Html.Attributes.alt "Aria" ] []


viewTrainAccent : Html Msg
viewTrainAccent =
    div [ class "login-train-row" ]
        [ img
            [ class "login-train"
            , Html.Attributes.src "/train.gif"
            , Html.Attributes.alt ""
            , attribute "aria-hidden" "true"
            ]
            []
        , span [ class "login-train-caption" ] [ text "Community PR queue" ]
        ]


viewDashboardShell : Model -> Html Msg
viewDashboardShell model =
    div [ class "page" ]
        [ viewTopbar model
        , viewTabs model.tab
        , main_ []
            [ case model.tab of
                Reviews ->
                    case model.dashboard of
                        Loading ->
                            div [ class "hero-panel" ]
                                [ div [ class "hero-header" ]
                                    [ h2 [ class "hero-title" ] [ text "PR reviews" ]
                                    , span [ class "hero-meta" ] [ text (model.startInput ++ " to " ++ model.endInput) ]
                                    ]
                                , div [ class "loading-state" ] [ text "Loading telemetry from Lens..." ]
                                ]

                        Failed errMsg ->
                            div []
                                [ div [ class "banner banner-error" ]
                                    [ span [] [ text errMsg ]
                                    , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Retry" ]
                                    ]
                                ]

                        Loaded data ->
                            viewLoadedDashboard model data

                Todo ->
                    viewTodo model

                Insights ->
                    viewInsights model

                Contributors ->
                    viewContributors model

                VerifiedMembers ->
                    viewVerifiedMembers model
            ]
        ]


viewTopbar : Model -> Html Msg
viewTopbar model =
    header [ class "topbar" ]
        [ div [ class "brand" ]
            [ div [ class "brand-mark" ]
                [ img [ class "brand-mark-img", Html.Attributes.src "/logo.png", Html.Attributes.alt "Aria" ] [] ]
            , div []
                [ h1 [ class "brand-title" ] [ text "Aria" ]
                , p [ class "brand-subtitle" ] [ text "LiteLLM Contributor PR Review Telemetry" ]
                ]
            ]
        , div [ class "controls" ]
            [ case model.tab of
                Reviews ->
                    div [ class "preset-group" ]
                        [ presetButton model.activePreset "mtd" "MTD"
                        , presetButton model.activePreset "7d" "7d"
                        , presetButton model.activePreset "14d" "14d"
                        , presetButton model.activePreset "30d" "30d"
                        ]

                Todo ->
                    text ""

                Insights ->
                    div [ class "preset-group" ]
                        [ insightsRangeButton model.insightsDays 7 "7d"
                        , insightsRangeButton model.insightsDays 30 "30d"
                        , insightsRangeButton model.insightsDays 90 "90d"
                        ]

                Contributors ->
                    text ""

                VerifiedMembers ->
                    text ""
            , case model.tab of
                Reviews ->
                    dateRangeForm model

                Todo ->
                    text ""

                Insights ->
                    text ""

                Contributors ->
                    text ""

                VerifiedMembers ->
                    text ""
            , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Refresh" ]
            , button [ class "btn btn-ghost", type_ "button", onClick ClickLogout ] [ text "Sign out" ]
            ]
        ]


insightsRangeButton : Int -> Int -> String -> Html Msg
insightsRangeButton activeDays days labelText =
    button
        [ type_ "button"
        , class
            (if activeDays == days then
                "preset-btn active"

             else
                "preset-btn"
            )
        , onClick (SelectInsightsDays days)
        ]
        [ text labelText ]


dateRangeForm : Model -> Html Msg
dateRangeForm model =
    form [ class "date-form", onSubmit ApplyCustomRange ]
        [ input
            [ class "date-input"
            , type_ "date"
            , value model.startInput
            , onInput StartDateChanged
            ]
            []
        , span [ class "date-sep" ] [ text "to" ]
        , input
            [ class "date-input"
            , type_ "date"
            , value model.endInput
            , onInput EndDateChanged
            ]
            []
        , button [ class "btn btn-primary", type_ "submit" ] [ text "Apply" ]
        ]


viewTabs : DashboardTab -> Html Msg
viewTabs active =
    div [ class "tab-row" ]
        [ tabButton active Reviews "Reviews"
        , tabButton active Todo "Todo"
        , tabButton active Insights "Insights"
        , tabButton active Contributors "Contributors"
        , tabButton active VerifiedMembers "Verified Members"
        ]


tabButton : DashboardTab -> DashboardTab -> String -> Html Msg
tabButton active tab labelText =
    button
        [ type_ "button"
        , class
            (if active == tab then
                "tab-btn active"

             else
                "tab-btn"
            )
        , onClick (SelectTab tab)
        ]
        [ text labelText ]


viewWorkerRestarting : String -> String -> RestartingState -> Html Msg
viewWorkerRestarting title metaText state =
    let
        statusDetail =
            if state.requestInFlight then
                "Checking if Aria is back online..."

            else
                "Retrying automatically in " ++ String.fromInt (max 1 state.countdownSeconds) ++ "s..."
    in
    div []
        [ section [ class "hero-panel hero-panel-compact" ]
            [ div [ class "hero-header" ]
                [ h2 [ class "hero-title" ] [ text title ]
                , div [ class "hero-meta" ] [ span [] [ text metaText ] ]
                ]
            ]
        , section [ class "card restarting-card", attribute "role" "status", attribute "aria-live" "polite" ]
            [ div [ class "restarting-spinner", attribute "aria-hidden" "true" ] []
            , p [ class "restarting-title" ] [ text "Aria is redeploying, this usually takes about a minute" ]
            , p [ class "restarting-meta" ] [ text statusDetail ]
            , button
                [ class "btn btn-ghost"
                , type_ "button"
                , disabled state.requestInFlight
                , onClick RefreshNow
                ]
                [ text "Retry now" ]
            ]
        ]


viewTodo : Model -> Html Msg
viewTodo model =
    case model.todo of
        TodoIdle ->
            div [ class "loading-state" ] [ text "Loading Discord PRs..." ]

        TodoLoading ->
            div [ class "loading-state" ] [ text "Loading Discord PRs..." ]

        TodoRestarting state ->
            viewWorkerRestarting "Todo" "Shared in Discord" state

        TodoFailed errMsg ->
            div [ class "banner banner-error" ]
                [ span [] [ text errMsg ]
                , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Retry" ]
                ]

        TodoLoaded payload ->
            viewTodoLoaded model payload


emptyAddPrDraft : String -> AddPrDraft
emptyAddPrDraft defaultClaimName =
    { prInput = ""
    , stage = "to_test"
    , claimedBy = defaultClaimName
    , maintainer = ""
    , notes = ""
    }


findTodoItem : TodoRemote -> Int -> Maybe TodoItem
findTodoItem remote number =
    case remote of
        TodoLoaded payload ->
            List.head (List.filter (\item -> item.number == number) payload.items)

        _ ->
            Nothing


recomputeTodoPayload : TodoPayload -> List TodoItem -> TodoPayload
recomputeTodoPayload payload items =
    let
        countStage key =
            List.length (List.filter (\item -> item.stage == key) items)

        stageCounts =
            { toTest = countStage "to_test"
            , testing = countStage "testing"
            , readyForMaintainer = countStage "ready_for_maintainer"
            , done = countStage "done"
            }

        unclaimedCount =
            List.length (List.filter (\item -> String.isEmpty item.claimedBy) items)

        addPerson person acc =
            let
                trimmed =
                    String.trim person

                lower =
                    String.toLower trimmed
            in
            if String.isEmpty trimmed || Dict.member lower acc then
                acc

            else
                Dict.insert lower trimmed acc

        peopleDict =
            List.foldl
                (\item acc ->
                    acc
                        |> addPerson item.claimedBy
                        |> addPerson item.maintainer
                )
                Dict.empty
                items

        knownPeople =
            peopleDict
                |> Dict.values
                |> List.sortBy String.toLower
    in
    { payload
        | items = items
        , total = List.length items
        , unclaimed = unclaimedCount
        , stageCounts = stageCounts
        , knownPeople = knownPeople
    }


applyTodoOptimisticPatch : Int -> TodoOptimisticPatch -> TodoPayload -> TodoPayload
applyTodoOptimisticPatch number patch payload =
    let
        updateItem item =
            if item.number /= number then
                item

            else
                let
                    nextClaimedBy =
                        Maybe.withDefault item.claimedBy patch.claimedBy

                    nextMaintainer =
                        Maybe.withDefault item.maintainer patch.maintainer

                    nextNotes =
                        Maybe.withDefault item.notes patch.notes

                    nextStage =
                        if item.status == "merged" || item.status == "closed" then
                            "done"

                        else
                            case patch.stage of
                                Just st ->
                                    if String.isEmpty st then
                                        if String.isEmpty nextClaimedBy then
                                            "to_test"

                                        else
                                            "testing"

                                    else
                                        st

                                Nothing ->
                                    item.stage
                in
                { item
                    | stage = nextStage
                    , claimedBy = nextClaimedBy
                    , claimedAt =
                        if String.isEmpty nextClaimedBy then
                            ""

                        else
                            item.claimedAt
                    , maintainer = nextMaintainer
                    , notes = nextNotes
                }
    in
    recomputeTodoPayload payload (List.map updateItem payload.items)


applyPendingTodoMutations : Dict Int Int -> List PendingTodoMutation -> TodoPayload -> TodoPayload
applyPendingTodoMutations cardBaseSeq pending basePayload =
    List.foldl
        (\mut acc ->
            let
                acceptedSeq =
                    Dict.get mut.number cardBaseSeq |> Maybe.withDefault 0
            in
            if mut.seq > acceptedSeq then
                applyTodoOptimisticPatch mut.number mut.patch acc

            else
                acc
        )
        basePayload
        pending


startOptimisticTodoMutation :
    Model
    -> Int
    -> TodoOptimisticPatch
    -> (Int -> Cmd Msg)
    -> ( Model, Cmd Msg )
startOptimisticTodoMutation model number patch makeCmd =
    let
        reqSeq =
            model.todoRequestSeq + 1

        mutation =
            { seq = reqSeq
            , number = number
            , patch = patch
            }

        nextPending =
            model.todoPendingMutations ++ [ mutation ]

        basePayload =
            case model.todoServerPayload of
                Just serverPayload ->
                    Just serverPayload

                Nothing ->
                    case model.todo of
                        TodoLoaded loaded ->
                            Just loaded

                        _ ->
                            Nothing

        nextTodo =
            case basePayload of
                Just base ->
                    TodoLoaded (applyPendingTodoMutations model.todoCardBaseSeq nextPending base)

                Nothing ->
                    model.todo
    in
    ( { model
        | todoRequestSeq = reqSeq
        , todoServerPayload = basePayload
        , todoPendingMutations = nextPending
        , todo = nextTodo
        , todoError = Nothing
      }
    , makeCmd reqSeq
    )


handleTodoMutationResult : Int -> Result ApiError TodoPayload -> Model -> ( Model, Cmd Msg )
handleTodoMutationResult reqSeq result model =
    let
        matchedMutation =
            List.head (List.filter (\m -> m.seq == reqSeq) model.todoPendingMutations)

        remainingPending =
            List.filter (\m -> m.seq /= reqSeq) model.todoPendingMutations
    in
    case result of
        Ok serverPayload ->
            let
                ( nextBase, nextBaseSeq, nextCardBaseSeq ) =
                    if reqSeq >= model.todoBaseSeq then
                        let
                            updatedCardSeqs =
                                case matchedMutation of
                                    Just mut ->
                                        Dict.insert mut.number reqSeq model.todoCardBaseSeq

                                    Nothing ->
                                        model.todoCardBaseSeq
                        in
                        ( serverPayload, reqSeq, updatedCardSeqs )

                    else
                        -- Older response arrived after a newer response was already accepted.
                        -- Keep the newer board snapshot and only apply this card's confirmed
                        -- patch if no newer mutation for the same card was already accepted.
                        case ( model.todoServerPayload, matchedMutation ) of
                            ( Just existingBase, Just mut ) ->
                                let
                                    cardAcceptedSeq =
                                        Dict.get mut.number model.todoCardBaseSeq
                                            |> Maybe.withDefault 0
                                in
                                if reqSeq > cardAcceptedSeq then
                                    ( applyTodoOptimisticPatch mut.number mut.patch existingBase
                                    , model.todoBaseSeq
                                    , Dict.insert mut.number reqSeq model.todoCardBaseSeq
                                    )

                                else
                                    ( existingBase, model.todoBaseSeq, model.todoCardBaseSeq )

                            ( Just existingBase, Nothing ) ->
                                ( existingBase, model.todoBaseSeq, model.todoCardBaseSeq )

                            ( Nothing, _ ) ->
                                ( serverPayload, reqSeq, model.todoCardBaseSeq )

                displayedPayload =
                    applyPendingTodoMutations nextCardBaseSeq remainingPending nextBase
            in
            ( { model
                | todo = TodoLoaded displayedPayload
                , todoServerPayload = Just nextBase
                , todoBaseSeq = nextBaseSeq
                , todoCardBaseSeq = nextCardBaseSeq
                , todoPendingMutations = remainingPending
                , todoError = Nothing
              }
            , Cmd.none
            )

        Err Unauthorized ->
            ( { model
                | authState = Unauthenticated
                , todo = TodoIdle
                , todoServerPayload = Nothing
                , todoPendingMutations = []
                , todoBaseSeq = 0
                , todoCardBaseSeq = Dict.empty
                , todoEditingCard = Nothing
              }
            , Cmd.none
            )

        Err err ->
            let
                isSuperseded =
                    case matchedMutation of
                        Just mut ->
                            let
                                cardAcceptedSeq =
                                    Dict.get mut.number model.todoCardBaseSeq
                                        |> Maybe.withDefault 0
                            in
                            reqSeq < cardAcceptedSeq

                        Nothing ->
                            False

                errMsg =
                    case err of
                        WorkerRestarting _ ->
                            "Aria is redeploying, this usually takes about a minute. Please retry shortly."

                        ServerMessage _ detail ->
                            detail

                        NetworkProblem detail ->
                            detail

                        Unauthorized ->
                            "Authentication required."

                revertedTodo =
                    case model.todoServerPayload of
                        Just base ->
                            TodoLoaded (applyPendingTodoMutations model.todoCardBaseSeq remainingPending base)

                        Nothing ->
                            model.todo
            in
            ( { model
                | todo = revertedTodo
                , todoPendingMutations = remainingPending
                , todoError =
                    if isSuperseded then
                        model.todoError

                    else
                        Just errMsg
              }
            , Cmd.none
            )


moveCardStage : Model -> Int -> String -> ( Model, Cmd Msg )
moveCardStage model number targetStage =
    case findTodoItem model.todo number of
        Nothing ->
            ( model, Cmd.none )

        Just item ->
            if item.stage == targetStage then
                ( model, Cmd.none )

            else if (item.status == "merged" || item.status == "closed") && targetStage /= "done" then
                ( { model | todoError = Just "Merged or closed PRs stay in Merged / Done." }, Cmd.none )

            else
                let
                    autoClaim =
                        if targetStage == "testing" && String.isEmpty item.claimedBy && not (String.isEmpty (String.trim model.claimName)) then
                            Just (String.trim model.claimName)

                        else
                            Nothing

                    patch =
                        { stage = Just targetStage
                        , claimedBy = autoClaim
                        , maintainer = Nothing
                        , notes = Nothing
                        }
                in
                startOptimisticTodoMutation
                    model
                    number
                    patch
                    (\reqSeq -> postMoveTodoStage reqSeq number targetStage autoClaim)


type alias KanbanColumnSpec =
    { key : String
    , label : String
    , shortLabel : String
    , accentClass : String
    , emptyHint : String
    }


kanbanColumns : List KanbanColumnSpec
kanbanColumns =
    [ { key = "to_test"
      , label = "To Test"
      , shortLabel = "To Test"
      , accentClass = "kanban-col-to-test"
      , emptyHint = "No PRs waiting to be tested."
      }
    , { key = "testing"
      , label = "Testing"
      , shortLabel = "Testing"
      , accentClass = "kanban-col-testing"
      , emptyHint = "Drag a PR here or click Start testing."
      }
    , { key = "ready_for_maintainer"
      , label = "Ready for Maintainer"
      , shortLabel = "Ready"
      , accentClass = "kanban-col-ready"
      , emptyHint = "Tested PRs awaiting CI approval & merge."
      }
    , { key = "done"
      , label = "Merged / Done"
      , shortLabel = "Done"
      , accentClass = "kanban-col-done"
      , emptyHint = "Merged and closed PRs land here automatically."
      }
    ]


prevStageOf : String -> Maybe String
prevStageOf stage =
    case stage of
        "testing" ->
            Just "to_test"

        "ready_for_maintainer" ->
            Just "testing"

        "done" ->
            Just "ready_for_maintainer"

        _ ->
            Nothing


nextStageOf : String -> Maybe ( String, String )
nextStageOf stage =
    case stage of
        "to_test" ->
            Just ( "testing", "Test →" )

        "testing" ->
            Just ( "ready_for_maintainer", "Hand off →" )

        "ready_for_maintainer" ->
            Just ( "done", "Done →" )

        _ ->
            Nothing


stageLabel : String -> String
stageLabel stage =
    case stage of
        "to_test" ->
            "To Test"

        "testing" ->
            "Testing"

        "ready_for_maintainer" ->
            "Ready for Maintainer"

        "done" ->
            "Merged / Done"

        _ ->
            stage


viewTodoLoaded : Model -> TodoPayload -> Html Msg
viewTodoLoaded model payload =
    let
        needle =
            String.toLower (String.trim model.todoFilter)

        assigneeFilter =
            model.todoAssigneeFilter

        filtered =
            payload.items
                |> List.filter (todoItemMatchesSearch needle)
                |> List.filter (todoItemMatchesAssignee assigneeFilter)

        visibleColumns =
            if model.todoHideDone then
                List.filter (\col -> col.key /= "done") kanbanColumns

            else
                kanbanColumns

        boardClass =
            if model.todoHideDone then
                "kanban-board kanban-board-3"

            else
                "kanban-board"

        doneCount =
            payload.stageCounts.done
    in
    div [ class "kanban-page" ]
        [ section [ class "hero-panel hero-panel-compact" ]
            [ div [ class "hero-header" ]
                [ h2 [ class "hero-title" ] [ text "PR Handoff Board" ]
                , div [ class "hero-meta" ]
                    [ span [] [ text payload.repository ]
                    , span [] [ text "·" ]
                    , span [] [ text (String.fromInt payload.total ++ " tracked") ]
                    , span [] [ text "·" ]
                    , span [] [ text (String.fromInt payload.openCount ++ " open") ]
                    ]
                ]
            , div [ class "hero-cards hero-cards-4" ]
                [ todoKpi "To Test" (String.fromInt payload.stageCounts.toTest) "Queued from Discord or added manually"
                , todoKpi "Testing" (String.fromInt payload.stageCounts.testing) "Currently being tested"
                , todoKpi "Ready for Maintainer" (String.fromInt payload.stageCounts.readyForMaintainer) "Handed off for CI approval & merge"
                , todoKpi "Merged / Done" (String.fromInt payload.stageCounts.done) "Auto-closed on merge or completed"
                ]
            ]
        , if not payload.available then
            div [ class "banner banner-error" ]
                [ text
                    (if String.isEmpty payload.detail then
                        "Contributor database is not configured."

                     else
                        payload.detail
                    )
                ]

          else
            text ""
        , case model.todoError of
            Just errMsg ->
                div [ class "banner banner-error" ] [ text errMsg ]

            Nothing ->
                text ""
        , section [ class "card kanban-shell" ]
            [ div [ class "kanban-toolbar" ]
                [ div [ class "kanban-toolbar-left" ]
                    [ input
                        [ class "search-input kanban-search"
                        , type_ "search"
                        , placeholder "Search #PR, title, author, maintainer, notes..."
                        , value model.todoFilter
                        , onInput TodoFilterChanged
                        ]
                        []
                    , select
                        [ class "select-input kanban-filter-select"
                        , value model.todoAssigneeFilter
                        , onInput TodoAssigneeFilterChanged
                        ]
                        ([ option [ value "" ] [ text "All assignees & maintainers" ]
                         , option [ value "__unassigned__" ] [ text "Unassigned only" ]
                         ]
                            ++ List.map
                                (\person ->
                                    option [ value person, selected (model.todoAssigneeFilter == person) ] [ text person ]
                                )
                                payload.knownPeople
                        )
                    , button
                        [ class
                            (if model.todoHideDone then
                                "btn btn-toggle-active"

                             else
                                "btn btn-ghost"
                            )
                        , type_ "button"
                        , onClick ToggleTodoHideDone
                        ]
                        [ text
                            (if model.todoHideDone then
                                "Show Done (" ++ String.fromInt doneCount ++ ")"

                             else
                                "Hide Done (" ++ String.fromInt doneCount ++ ")"
                            )
                        ]
                    ]
                , div [ class "kanban-toolbar-right" ]
                    [ button
                        [ class "btn btn-primary"
                        , type_ "button"
                        , disabled (not payload.available)
                        , onClick OpenAddPrModal
                        ]
                        [ text "+ Add PR" ]
                    ]
                ]
            , if not payload.available then
                viewTodoEmpty "The board appears once the dashboard can read the bot database."

              else if List.isEmpty payload.items then
                div [ class "kanban-empty-wrap" ]
                    [ viewTodoEmpty "No pull requests on the board yet. Share a link in Discord, ask @Aria to link a PR, or click + Add PR." ]

              else
                div [ class boardClass ]
                    (List.map (viewKanbanColumn model filtered) visibleColumns)
            ]
        , viewKnownPeopleDatalist payload.knownPeople
        , case model.todoEditingCard of
            Just draft ->
                viewTodoCardDrawer model draft (findTodoItem model.todo draft.number)

            Nothing ->
                text ""
        , if model.todoAddOpen then
            viewAddPrModal model

          else
            text ""
        ]


viewKnownPeopleDatalist : List String -> Html Msg
viewKnownPeopleDatalist people =
    datalist [ id "todo-known-people" ]
        (List.map (\person -> option [ value person ] []) people)


viewKanbanColumn : Model -> List TodoItem -> KanbanColumnSpec -> Html Msg
viewKanbanColumn model items col =
    let
        colItems =
            List.filter (\item -> item.stage == col.key) items

        isDropTarget =
            model.todoDragOverStage == Just col.key && model.todoDraggingPr /= Nothing

        colClass =
            "kanban-col "
                ++ col.accentClass
                ++ (if isDropTarget then
                        " kanban-col-drop-active"

                    else
                        ""
                   )
    in
    div
        [ class colClass
        , preventDefaultOn "dragover" (Decode.succeed ( DragOverStage col.key, True ))
        , on "dragleave" (Decode.succeed (DragLeaveStage col.key))
        , preventDefaultOn "drop" (Decode.succeed ( DropOnStage col.key, True ))
        ]
        [ div [ class "kanban-col-header" ]
            [ span [ class "kanban-col-title" ] [ text col.label ]
            , span [ class "kanban-col-count" ] [ text (String.fromInt (List.length colItems)) ]
            ]
        , div [ class "kanban-col-body" ]
            (if List.isEmpty colItems then
                [ div [ class "kanban-col-empty" ] [ text col.emptyHint ] ]

             else
                List.map (viewKanbanCard model) colItems
            )
        ]


viewKanbanCard : Model -> TodoItem -> Html Msg
viewKanbanCard model item =
    let
        isDragging =
            model.todoDraggingPr == Just item.number

        lockedDone =
            item.status == "merged" || item.status == "closed"

        cardClass =
            "kanban-card"
                ++ (if isDragging then
                        " kanban-card-dragging"

                    else
                        ""
                   )

        dragAttrs =
            if lockedDone then
                []

            else
                [ attribute "draggable" "true"
                , attribute "data-pr-drag" (String.fromInt item.number)
                , on "dragstart" (Decode.succeed (DragStartPr item.number))
                , on "dragend" (Decode.succeed DragEndPr)
                ]
    in
    div
        ([ class cardClass
         , onClick (OpenTodoCard item.number)
         ]
            ++ dragAttrs
        )
        [ div [ class "kanban-card-top" ]
            [ a
                [ class "kanban-pr-link"
                , href item.url
                , target "_blank"
                , rel "noopener noreferrer"
                , stopPropagationOn "click" (Decode.succeed ( NoOp, True ))
                ]
                [ text ("#" ++ String.fromInt item.number) ]
            , div [ class "kanban-card-badges" ]
                [ statusPill item.status
                , if String.isEmpty item.age then
                    text ""

                  else
                    span [ class "kanban-age" ] [ text item.age ]
                ]
            ]
        , p [ class "kanban-card-title", title item.title ] [ text item.title ]
        , div [ class "kanban-card-author" ]
            [ viewSmallAvatar item
            , if String.isEmpty item.githubLogin then
                span [ class "kanban-author-login muted" ] [ text "GitHub unknown" ]

              else
                a
                    [ class "kanban-author-login"
                    , href item.githubUrl
                    , target "_blank"
                    , rel "noopener noreferrer"
                    , stopPropagationOn "click" (Decode.succeed ( NoOp, True ))
                    ]
                    [ text item.githubLogin ]
            , if not (String.isEmpty item.discordUrl) then
                a
                    [ class "kanban-discord-link"
                    , href item.discordUrl
                    , target "_blank"
                    , rel "noopener noreferrer"
                    , title "Open in Discord"
                    , stopPropagationOn "click" (Decode.succeed ( NoOp, True ))
                    ]
                    [ text "Discord ↗" ]

              else
                text ""
            , if item.cardSource == "manual" then
                span [ class "kanban-manual-tag" ] [ text "manual" ]

              else
                text ""
            ]
        , div [ class "kanban-card-people" ]
            [ if String.isEmpty item.claimedBy then
                span [ class "kanban-chip kanban-chip-unassigned" ] [ text "Unassigned" ]

              else
                span [ class "kanban-chip kanban-chip-assignee", title "Tester / Assignee" ]
                    [ text item.claimedBy ]
            , if String.isEmpty item.maintainer then
                text ""

              else
                span [ class "kanban-chip kanban-chip-maintainer", title "Handoff maintainer for CI & merge" ]
                    [ text ("→ " ++ item.maintainer) ]
            ]
        , if String.isEmpty item.notes then
            text ""

          else
            p [ class "kanban-card-notes", title item.notes ] [ text item.notes ]
        , div [ class "kanban-card-footer" ]
            [ div [ class "kanban-stage-controls" ]
                [ case ( lockedDone, prevStageOf item.stage ) of
                    ( False, Just prevKey ) ->
                        button
                            [ class "btn btn-ghost btn-micro"
                            , type_ "button"
                            , title ("Move back to " ++ stageLabel prevKey)
                            , stopPropagationOn "click" (Decode.succeed ( MoveTodoStage item.number prevKey, True ))
                            ]
                            [ text
                                (if item.stage == "done" then
                                    "← Reopen"

                                 else
                                    "←"
                                )
                            ]

                    _ ->
                        text ""
                , case ( lockedDone, nextStageOf item.stage ) of
                    ( False, Just ( nextKey, nextLabel ) ) ->
                        button
                            [ class "btn btn-ghost btn-micro kanban-btn-advance"
                            , type_ "button"
                            , title ("Move to " ++ stageLabel nextKey)
                            , stopPropagationOn "click" (Decode.succeed ( MoveTodoStage item.number nextKey, True ))
                            ]
                            [ text nextLabel ]

                    _ ->
                        text ""
                ]
            , button
                [ class "btn btn-ghost btn-micro"
                , type_ "button"
                , stopPropagationOn "click" (Decode.succeed ( OpenTodoCard item.number, True ))
                ]
                [ text "Edit" ]
            ]
        ]


viewTodoCardDrawer : Model -> TodoCardDraft -> Maybe TodoItem -> Html Msg
viewTodoCardDrawer _ draft maybeItem =
    let
        lockedDone =
            case maybeItem of
                Just item ->
                    item.status == "merged" || item.status == "closed"

                Nothing ->
                    False

        notesLen =
            String.length draft.notes
    in
    div [ class "kanban-overlay", onClick CloseTodoCard ]
        [ div
            [ class "kanban-drawer"
            , stopPropagationOn "click" (Decode.succeed ( NoOp, True ))
            ]
            [ div [ class "kanban-drawer-header" ]
                [ div [ class "kanban-drawer-title-group" ]
                    [ span [ class "kanban-drawer-pr-num" ] [ text ("PR #" ++ String.fromInt draft.number) ]
                    , case maybeItem of
                        Just item ->
                            statusPill item.status

                        Nothing ->
                            text ""
                    ]
                , button
                    [ class "btn btn-ghost btn-tiny"
                    , type_ "button"
                    , onClick CloseTodoCard
                    ]
                    [ text "Close" ]
                ]
            , case maybeItem of
                Just item ->
                    div [ class "kanban-drawer-summary" ]
                        [ h3 [ class "kanban-drawer-pr-title" ] [ text item.title ]
                        , div [ class "kanban-drawer-links" ]
                            [ a
                                [ class "btn btn-ghost btn-tiny"
                                , href item.url
                                , target "_blank"
                                , rel "noopener noreferrer"
                                ]
                                [ text "Open on GitHub ↗" ]
                            , if String.isEmpty item.discordUrl then
                                text ""

                              else
                                a
                                    [ class "btn btn-ghost btn-tiny"
                                    , href item.discordUrl
                                    , target "_blank"
                                    , rel "noopener noreferrer"
                                    ]
                                    [ text "Open in Discord ↗" ]
                            , if String.isEmpty item.age then
                                text ""

                              else
                                span [ class "kanban-drawer-age" ] [ text ("Age " ++ item.age) ]
                            ]
                        , div [ class "kanban-drawer-author" ]
                            [ viewSmallAvatar item
                            , span []
                                [ text
                                    (if String.isEmpty item.githubLogin then
                                        "GitHub author unknown"

                                     else
                                        "Author: " ++ item.githubLogin
                                    )
                                ]
                            , if String.isEmpty item.discordId then
                                text ""

                              else
                                span [ class "contributor-discord" ] [ text ("Discord " ++ item.discordId) ]
                            ]
                        ]

                Nothing ->
                    text ""
            , form [ class "kanban-drawer-form", onSubmit SaveTodoCard ]
                [ div [ class "kanban-field" ]
                    [ label [ class "kanban-field-label" ] [ text "Board stage" ]
                    , div [ class "kanban-stage-picker" ]
                        (List.map
                            (\col ->
                                button
                                    [ class
                                        (if draft.stage == col.key then
                                            "kanban-stage-opt active"

                                         else
                                            "kanban-stage-opt"
                                        )
                                    , type_ "button"
                                    , disabled (lockedDone && col.key /= "done")
                                    , onClick (EditCardStageChanged col.key)
                                    ]
                                    [ text col.shortLabel ]
                            )
                            kanbanColumns
                        )
                    , if lockedDone then
                        p [ class "kanban-field-hint" ] [ text "This PR is merged or closed on GitHub, so it stays in Merged / Done." ]

                      else
                        text ""
                    ]
                , div [ class "kanban-field" ]
                    [ label [ class "kanban-field-label", for "drawer-claimed-by" ] [ text "Tested by / Assignee" ]
                    , div [ class "kanban-input-row" ]
                        [ input
                            [ class "text-input"
                            , id "drawer-claimed-by"
                            , type_ "text"
                            , placeholder "e.g. Mubashir"
                            , Html.Attributes.maxlength 40
                            , attribute "list" "todo-known-people"
                            , value draft.claimedBy
                            , onInput EditCardClaimedByChanged
                            ]
                            []
                        , if String.isEmpty draft.claimedBy then
                            text ""

                          else
                            button
                                [ class "btn btn-ghost btn-tiny"
                                , type_ "button"
                                , onClick (EditCardClaimedByChanged "")
                                ]
                                [ text "Clear" ]
                        ]
                    ]
                , div [ class "kanban-field" ]
                    [ label [ class "kanban-field-label", for "drawer-maintainer" ] [ text "Handoff maintainer (CI approval & merge)" ]
                    , div [ class "kanban-input-row" ]
                        [ input
                            [ class "text-input"
                            , id "drawer-maintainer"
                            , type_ "text"
                            , placeholder "e.g. Ishaan, Krrish"
                            , Html.Attributes.maxlength 40
                            , attribute "list" "todo-known-people"
                            , value draft.maintainer
                            , onInput EditCardMaintainerChanged
                            ]
                            []
                        , if String.isEmpty draft.maintainer then
                            text ""

                          else
                            button
                                [ class "btn btn-ghost btn-tiny"
                                , type_ "button"
                                , onClick (EditCardMaintainerChanged "")
                                ]
                                [ text "Clear" ]
                        ]
                    ]
                , div [ class "kanban-field" ]
                    [ div [ class "kanban-field-label-row" ]
                        [ label [ class "kanban-field-label", for "drawer-notes" ] [ text "Test & handoff notes" ]
                        , span [ class "kanban-char-count" ] [ text (String.fromInt notesLen ++ " / 1000") ]
                        ]
                    , textarea
                        [ class "text-input kanban-textarea"
                        , id "drawer-notes"
                        , placeholder "What you tested, repro steps, CI status, caveats for the maintainer..."
                        , Html.Attributes.maxlength 1000
                        , attribute "rows" "5"
                        , value draft.notes
                        , onInput EditCardNotesChanged
                        ]
                        []
                    ]
                , div [ class "kanban-drawer-actions" ]
                    [ button
                        [ class "btn btn-primary"
                        , type_ "submit"
                        ]
                        [ text "Save changes" ]
                    , if not lockedDone && draft.stage /= "ready_for_maintainer" then
                        button
                            [ class "btn btn-handoff"
                            , type_ "button"
                            , onClick HandoffTodoCard
                            ]
                            [ text "Mark Ready for Maintainer" ]

                      else
                        text ""
                    , button
                        [ class "btn btn-ghost"
                        , type_ "button"
                        , onClick CloseTodoCard
                        ]
                        [ text "Cancel" ]
                    ]
                ]
            ]
        ]


viewAddPrModal : Model -> Html Msg
viewAddPrModal model =
    let
        draft =
            model.todoAddDraft
    in
    div [ class "kanban-overlay kanban-overlay-center", onClick CloseAddPrModal ]
        [ div
            [ class "kanban-modal"
            , stopPropagationOn "click" (Decode.succeed ( NoOp, True ))
            ]
            [ div [ class "kanban-drawer-header" ]
                [ h3 [ class "card-title" ] [ text "Add PR to Handoff Board" ]
                , button
                    [ class "btn btn-ghost btn-tiny"
                    , type_ "button"
                    , onClick CloseAddPrModal
                    ]
                    [ text "Close" ]
                ]
            , form [ class "kanban-drawer-form", onSubmit SubmitAddPr ]
                [ div [ class "kanban-field" ]
                    [ label [ class "kanban-field-label", for "add-pr-input" ] [ text "PR number or GitHub URL" ]
                    , input
                        [ class "text-input"
                        , id "add-pr-input"
                        , type_ "text"
                        , placeholder "#59495 or https://github.com/BerriAI/litellm/pull/59495"
                        , value draft.prInput
                        , onInput AddPrInputChanged
                        ]
                        []
                    ]
                , div [ class "kanban-field-grid" ]
                    [ div [ class "kanban-field" ]
                        [ label [ class "kanban-field-label", for "add-pr-stage" ] [ text "Column" ]
                        , select
                            [ class "select-input"
                            , id "add-pr-stage"
                            , value draft.stage
                            , onInput AddPrStageChanged
                            ]
                            (List.map
                                (\col ->
                                    option [ value col.key, selected (draft.stage == col.key) ] [ text col.label ]
                                )
                                kanbanColumns
                            )
                        ]
                    , div [ class "kanban-field" ]
                        [ label [ class "kanban-field-label", for "add-pr-assignee" ] [ text "Tested by / Assignee" ]
                        , input
                            [ class "text-input"
                            , id "add-pr-assignee"
                            , type_ "text"
                            , placeholder "Optional (e.g. Mubashir)"
                            , Html.Attributes.maxlength 40
                            , attribute "list" "todo-known-people"
                            , value draft.claimedBy
                            , onInput AddPrClaimedByChanged
                            ]
                            []
                        ]
                    ]
                , div [ class "kanban-field" ]
                    [ label [ class "kanban-field-label", for "add-pr-maintainer" ] [ text "Handoff maintainer" ]
                    , input
                        [ class "text-input"
                        , id "add-pr-maintainer"
                        , type_ "text"
                        , placeholder "Optional (e.g. Ishaan)"
                        , Html.Attributes.maxlength 40
                        , attribute "list" "todo-known-people"
                        , value draft.maintainer
                        , onInput AddPrMaintainerChanged
                        ]
                        []
                    ]
                , div [ class "kanban-field" ]
                    [ label [ class "kanban-field-label", for "add-pr-notes" ] [ text "Test / handoff notes" ]
                    , textarea
                        [ class "text-input kanban-textarea"
                        , id "add-pr-notes"
                        , placeholder "Optional notes on what needs testing or CI approval..."
                        , Html.Attributes.maxlength 1000
                        , attribute "rows" "3"
                        , value draft.notes
                        , onInput AddPrNotesChanged
                        ]
                        []
                    ]
                , div [ class "kanban-drawer-actions" ]
                    [ button
                        [ class "btn btn-primary"
                        , type_ "submit"
                        , disabled model.todoAddBusy
                        ]
                        [ text
                            (if model.todoAddBusy then
                                "Adding..."

                             else
                                "Add PR"
                            )
                        ]
                    , button
                        [ class "btn btn-ghost"
                        , type_ "button"
                        , disabled model.todoAddBusy
                        , onClick CloseAddPrModal
                        ]
                        [ text "Cancel" ]
                    ]
                ]
            ]
        ]


todoKpi : String -> String -> String -> Html Msg
todoKpi labelText valueText subText =
    div [ class "kpi-card kpi-card-compact" ]
        [ div []
            [ p [ class "kpi-label" ] [ text labelText ]
            , p [ class "kpi-value" ] [ text valueText ]
            ]
        , p [ class "kpi-sub" ] [ text subText ]
        ]


viewTodoEmpty : String -> Html Msg
viewTodoEmpty message =
    div [ class "todo-empty" ]
        [ img
            [ class "todo-empty-train"
            , Html.Attributes.src "/train.gif"
            , Html.Attributes.alt ""
            , attribute "aria-hidden" "true"
            ]
            []
        , p [ class "empty-state" ] [ text message ]
        ]



-- INSIGHTS TAB


viewInsights : Model -> Html Msg
viewInsights model =
    case model.insights of
        InsightsIdle ->
            div [ class "loading-state" ] [ text "Loading Discord server insights..." ]

        InsightsLoading ->
            div [ class "hero-panel hero-panel-compact" ]
                [ div [ class "hero-header" ]
                    [ h2 [ class "hero-title" ] [ text "Insights" ]
                    , span [ class "hero-meta" ] [ text ("Last " ++ String.fromInt model.insightsDays ++ " days UTC") ]
                    ]
                , div [ class "loading-state" ] [ text "Loading Discord server insights..." ]
                ]

        InsightsRestarting state ->
            viewWorkerRestarting "Insights" ("Last " ++ String.fromInt model.insightsDays ++ " days UTC") state

        InsightsFailed errMsg ->
            div [ class "banner banner-error" ]
                [ span [] [ text errMsg ]
                , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Retry" ]
                ]

        InsightsLoaded payload ->
            viewInsightsLoaded model payload


viewInsightsLoaded : Model -> InsightsPayload -> Html Msg
viewInsightsLoaded model payload =
    let
        metaRange =
            if String.isEmpty payload.startDate || String.isEmpty payload.endDate then
                "Last " ++ String.fromInt payload.days ++ "d UTC"

            else
                payload.startDate ++ " to " ++ payload.endDate ++ " (" ++ String.fromInt payload.days ++ "d UTC)"

        hasAnyData =
            insightsHasData payload
    in
    div []
        [ section [ class "hero-panel hero-panel-compact" ]
            [ div [ class "hero-header" ]
                [ h2 [ class "hero-title" ] [ text "Insights" ]
                , div [ class "hero-meta" ]
                    [ span [] [ text payload.guildName ]
                    , span [] [ text "·" ]
                    , span [] [ text metaRange ]
                    ]
                ]
            , div [ class "hero-cards hero-cards-4" ]
                [ viewMembersKpi payload
                , viewJoinsLeavesKpi payload
                , viewMessagesKpi payload
                , viewActiveMembersKpi payload
                ]
            ]
        , if not payload.available then
            div [ class "banner banner-error" ]
                [ span []
                    [ text
                        (if String.isEmpty payload.detail then
                            "Worker insights API is not configured."

                         else
                            payload.detail
                        )
                    ]
                , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Retry" ]
                ]

          else
            text ""
        , if payload.available && not (List.isEmpty payload.warnings) then
            div [ class "banner banner-warn" ]
                [ span [] [ text (String.join " " payload.warnings) ] ]

          else
            text ""
        , if not payload.available then
            section [ class "card" ]
                [ viewTodoEmpty "Discord server insights appear once the dashboard can reach the worker internal API." ]

          else if not hasAnyData then
            section [ class "card" ]
                [ viewTodoEmpty "No Discord server activity has been recorded for this window yet." ]

          else
            div []
                [ div [ class "two-col" ]
                    [ viewMemberCountCard model.insightsHover payload
                    , viewJoinsLeavesCard model.insightsHover payload
                    ]
                , div [ class "two-col" ]
                    [ viewMessagesPerDayCard model.insightsHover payload
                    , viewActiveMembersCard model.insightsHover payload
                    ]
                , viewTopChannelsCard payload
                ]
        ]


insightsHasData : InsightsPayload -> Bool
insightsHasData payload =
    let
        hasDailyPoint pt =
            pt.memberCount
                /= Nothing
                || Maybe.withDefault 0 pt.joins
                > 0
                || Maybe.withDefault 0 pt.leaves
                > 0
                || Maybe.withDefault 0 pt.messages
                > 0
                || Maybe.withDefault 0 pt.activeMembers
                > 0
    in
    payload.totals.latestMemberCount
        /= Nothing
        || not (List.isEmpty payload.topChannels)
        || List.any hasDailyPoint payload.daily


viewMembersKpi : InsightsPayload -> Html Msg
viewMembersKpi payload =
    let
        unavail =
            payload.metrics.memberCount /= "available"

        badge =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else
                case payload.totals.memberCountChange of
                    Just delta ->
                        if delta > 0 then
                            span [ class "pill pill-ok" ] [ text (formatSignedInt delta) ]

                        else if delta < 0 then
                            span [ class "pill pill-err" ] [ text (formatSignedInt delta) ]

                        else
                            span [ class "pill pill-neutral" ] [ text "0" ]

                    Nothing ->
                        text ""

        valueText =
            if unavail then
                "Unavailable"

            else
                case payload.totals.latestMemberCount of
                    Just count ->
                        formatInt count

                    Nothing ->
                        "—"

        subText =
            if unavail then
                "Guilds intent disabled"

            else
                "Latest daily guild snapshot"
    in
    insightsKpiCard "Members" badge valueText subText unavail


viewJoinsLeavesKpi : InsightsPayload -> Html Msg
viewJoinsLeavesKpi payload =
    let
        unavail =
            payload.metrics.memberJoins /= "available" || payload.metrics.memberLeaves /= "available"

        joinsVal =
            Maybe.withDefault 0 payload.totals.joins

        leavesVal =
            Maybe.withDefault 0 payload.totals.leaves

        netVal =
            Maybe.withDefault (joinsVal - leavesVal) payload.totals.netMembers

        badge =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else if netVal > 0 then
                span [ class "pill pill-ok" ] [ text (formatSignedInt netVal ++ " net") ]

            else if netVal < 0 then
                span [ class "pill pill-err" ] [ text (formatSignedInt netVal ++ " net") ]

            else
                span [ class "pill pill-neutral" ] [ text "0 net" ]

        valueText =
            if unavail then
                "Unavailable"

            else
                formatSignedInt netVal

        subText =
            if unavail then
                "Needs DISCORD_MEMBERS_INTENT=true"

            else
                formatInt joinsVal ++ " joined · " ++ formatInt leavesVal ++ " left"
    in
    insightsKpiCard "Joins vs leaves" badge valueText subText unavail


viewMessagesKpi : InsightsPayload -> Html Msg
viewMessagesKpi payload =
    let
        unavail =
            payload.metrics.messages /= "available"

        badge =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else
                text ""

        valueText =
            if unavail then
                "Unavailable"

            else
                case payload.totals.messages of
                    Just total ->
                        formatInt total

                    Nothing ->
                        "—"

        subText =
            if unavail then
                "Guild messages intent disabled"

            else
                case payload.totals.avgDailyMessages of
                    Just avgVal ->
                        formatFixed 1 avgVal ++ " avg / day · humans only"

                    Nothing ->
                        "Human messages only"
    in
    insightsKpiCard "Messages" badge valueText subText unavail


viewActiveMembersKpi : InsightsPayload -> Html Msg
viewActiveMembersKpi payload =
    let
        unavail =
            payload.metrics.activeMembers /= "available"

        badge =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else
                text ""

        valueText =
            if unavail then
                "Unavailable"

            else
                case payload.totals.uniqueActiveMembers of
                    Just total ->
                        formatInt total

                    Nothing ->
                        "—"

        subText =
            if unavail then
                "Guild messages intent disabled"

            else
                let
                    avgStr =
                        payload.totals.avgDailyActiveMembers
                            |> Maybe.map (formatFixed 1)
                            |> Maybe.withDefault "0.0"

                    peakStr =
                        payload.totals.peakDailyActiveMembers
                            |> Maybe.map formatInt
                            |> Maybe.withDefault "0"
                in
                avgStr ++ " avg / day · " ++ peakStr ++ " peak"
    in
    insightsKpiCard "Active members" badge valueText subText unavail


insightsKpiCard : String -> Html Msg -> String -> String -> Bool -> Html Msg
insightsKpiCard labelText badge valueText subText isUnavailable =
    div [ class "kpi-card kpi-card-compact" ]
        [ div []
            [ p [ class "kpi-label" ]
                [ span [] [ text labelText ]
                , badge
                ]
            , p
                [ class
                    (if isUnavailable then
                        "kpi-value kpi-value-unavailable"

                     else
                        "kpi-value kpi-value-insights"
                    )
                ]
                [ text valueText ]
            ]
        , p [ class "kpi-sub" ] [ text subText ]
        ]


hoveredIndexFor : InsightsChart -> Maybe ( InsightsChart, Int ) -> Maybe Int
hoveredIndexFor target hoverState =
    case hoverState of
        Just ( chart, idx ) ->
            if chart == target then
                Just idx

            else
                Nothing

        Nothing ->
            Nothing


viewMemberCountCard : Maybe ( InsightsChart, Int ) -> InsightsPayload -> Html Msg
viewMemberCountCard hoverState payload =
    let
        unavail =
            payload.metrics.memberCount /= "available"

        points =
            List.filterMap
                (\pt ->
                    pt.memberCount
                        |> Maybe.map (\c -> { date = pt.date, value = toFloat c, intVal = c })
                )
                payload.daily

        hoveredIdx =
            hoveredIndexFor ChartMembers hoverState

        hoveredPoint =
            hoveredIdx |> Maybe.andThen (\i -> getAt i points)

        tooltip =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else
                case hoveredPoint of
                    Just pt ->
                        div [ class "chart-tooltip" ]
                            [ span [ class "kpi-strong" ] [ text pt.date ]
                            , span [] [ text (formatInt pt.intVal ++ " members") ]
                            ]

                    Nothing ->
                        case payload.totals.latestMemberCount of
                            Just count ->
                                div [ class "chart-tooltip" ]
                                    [ span [ class "muted" ] [ text "Latest:" ]
                                    , span [ class "kpi-strong" ] [ text (formatInt count) ]
                                    ]

                            Nothing ->
                                text ""
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Member count trend" ]
                , p [ class "card-subtitle" ] [ text "Daily UTC total guild member snapshots" ]
                ]
            , tooltip
            ]
        , if unavail then
            div [ class "empty-state" ] [ text "Unavailable — guilds intent is disabled." ]

          else if List.isEmpty points then
            div [ class "empty-state" ] [ text "No member count snapshots recorded in this window." ]

          else
            div [ class "chart-wrap" ]
                [ viewInsightsAreaSvg
                    { chart = ChartMembers
                    , gradientId = "ariaMembersFill"
                    , strokeClass = "chart-line"
                    , topColor = "#5aa9e6"
                    , bottomColor = "#a3d3ff"
                    , zoomMin = True
                    , hoveredIdx = hoveredIdx
                    , points = points
                    }
                ]
        ]


viewJoinsLeavesCard : Maybe ( InsightsChart, Int ) -> InsightsPayload -> Html Msg
viewJoinsLeavesCard hoverState payload =
    let
        unavail =
            payload.metrics.memberJoins /= "available" || payload.metrics.memberLeaves /= "available"

        hoveredIdx =
            hoveredIndexFor ChartJoinsLeaves hoverState

        hoveredDay =
            hoveredIdx |> Maybe.andThen (\i -> getAt i payload.daily)

        tooltip =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else
                case hoveredDay of
                    Just day ->
                        let
                            j =
                                Maybe.withDefault 0 day.joins

                            l =
                                Maybe.withDefault 0 day.leaves
                        in
                        div [ class "chart-tooltip" ]
                            [ span [ class "kpi-strong" ] [ text day.date ]
                            , span [ class "insights-join-text" ] [ text ("+" ++ formatInt j) ]
                            , span [ class "insights-leave-text" ] [ text ("-" ++ formatInt l) ]
                            ]

                    Nothing ->
                        div [ class "chart-legend" ]
                            [ span [ class "legend-item" ]
                                [ span [ class "legend-swatch legend-join" ] []
                                , text "Joins"
                                ]
                            , span [ class "legend-item" ]
                                [ span [ class "legend-swatch legend-leave" ] []
                                , text "Leaves"
                                ]
                            ]
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Joins vs leaves" ]
                , p [ class "card-subtitle" ] [ text "Daily human member joins and departures (UTC)" ]
                ]
            , tooltip
            ]
        , if unavail then
            div [ class "empty-state" ]
                [ text "Unavailable — enable Server Members Intent and set DISCORD_MEMBERS_INTENT=true." ]

          else if List.isEmpty payload.daily then
            div [ class "empty-state" ] [ text "No join or leave events recorded in this window." ]

          else
            div [ class "chart-wrap" ] [ viewJoinsLeavesSvg hoveredIdx payload.daily ]
        ]


viewMessagesPerDayCard : Maybe ( InsightsChart, Int ) -> InsightsPayload -> Html Msg
viewMessagesPerDayCard hoverState payload =
    let
        unavail =
            payload.metrics.messages /= "available"

        points =
            List.map
                (\pt ->
                    let
                        v =
                            Maybe.withDefault 0 pt.messages
                    in
                    { date = pt.date, value = toFloat v, intVal = v }
                )
                payload.daily

        hoveredIdx =
            hoveredIndexFor ChartMessages hoverState

        hoveredPoint =
            hoveredIdx |> Maybe.andThen (\i -> getAt i points)

        tooltip =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else
                case hoveredPoint of
                    Just pt ->
                        div [ class "chart-tooltip" ]
                            [ span [ class "kpi-strong" ] [ text pt.date ]
                            , span [] [ text (formatInt pt.intVal ++ " msgs") ]
                            ]

                    Nothing ->
                        div [ class "chart-tooltip" ]
                            [ span [ class "muted" ] [ text "Total:" ]
                            , span [ class "kpi-strong" ] [ text (formatInt (Maybe.withDefault 0 payload.totals.messages)) ]
                            ]
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Messages per day" ]
                , p [ class "card-subtitle" ] [ text "Human guild messages counted per UTC day (no content stored)" ]
                ]
            , tooltip
            ]
        , if unavail then
            div [ class "empty-state" ] [ text "Unavailable — guild_messages intent is disabled." ]

          else if List.isEmpty points then
            div [ class "empty-state" ] [ text "No messages recorded in this window." ]

          else
            div [ class "chart-wrap" ]
                [ viewInsightsAreaSvg
                    { chart = ChartMessages
                    , gradientId = "ariaMessagesFill"
                    , strokeClass = "chart-line"
                    , topColor = "#1f6fb2"
                    , bottomColor = "#a3d3ff"
                    , zoomMin = False
                    , hoveredIdx = hoveredIdx
                    , points = points
                    }
                ]
        ]


viewActiveMembersCard : Maybe ( InsightsChart, Int ) -> InsightsPayload -> Html Msg
viewActiveMembersCard hoverState payload =
    let
        unavail =
            payload.metrics.activeMembers /= "available"

        points =
            List.map
                (\pt ->
                    let
                        v =
                            Maybe.withDefault 0 pt.activeMembers
                    in
                    { date = pt.date, value = toFloat v, intVal = v }
                )
                payload.daily

        hoveredIdx =
            hoveredIndexFor ChartActive hoverState

        hoveredPoint =
            hoveredIdx |> Maybe.andThen (\i -> getAt i points)

        tooltip =
            if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

            else
                case hoveredPoint of
                    Just pt ->
                        div [ class "chart-tooltip" ]
                            [ span [ class "kpi-strong" ] [ text pt.date ]
                            , span [] [ text (formatInt pt.intVal ++ " active") ]
                            ]

                    Nothing ->
                        div [ class "chart-tooltip" ]
                            [ span [ class "muted" ] [ text "Unique:" ]
                            , span [ class "kpi-strong" ] [ text (formatInt (Maybe.withDefault 0 payload.totals.uniqueActiveMembers)) ]
                            ]
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Active members per day" ]
                , p [ class "card-subtitle" ] [ text "Unique human posters per UTC day (SHA-256 hashed IDs)" ]
                ]
            , tooltip
            ]
        , if unavail then
            div [ class "empty-state" ] [ text "Unavailable — guild_messages intent is disabled." ]

          else if List.isEmpty points then
            div [ class "empty-state" ] [ text "No active member activity recorded in this window." ]

          else
            div [ class "chart-wrap" ]
                [ viewInsightsAreaSvg
                    { chart = ChartActive
                    , gradientId = "ariaActiveFill"
                    , strokeClass = "chart-line chart-line-teal"
                    , topColor = "#158063"
                    , bottomColor = "#a7ebd5"
                    , zoomMin = False
                    , hoveredIdx = hoveredIdx
                    , points = points
                    }
                ]
        ]


viewInsightsAreaSvg :
    { chart : InsightsChart
    , gradientId : String
    , strokeClass : String
    , topColor : String
    , bottomColor : String
    , zoomMin : Bool
    , hoveredIdx : Maybe Int
    , points : List { date : String, value : Float, intVal : Int }
    }
    -> Svg Msg
viewInsightsAreaSvg cfg =
    let
        width =
            540.0

        height =
            215.0

        padLeft =
            54.0

        padRight =
            18.0

        padTop =
            16.0

        padBottom =
            34.0

        plotW =
            width - padLeft - padRight

        plotH =
            height - padTop - padBottom

        rawMax =
            List.foldl (\p m -> max m p.value) 0.0 cfg.points

        rawMin =
            case cfg.points of
                [] ->
                    0.0

                first :: rest ->
                    List.foldl (\p m -> min m p.value) first.value rest

        ( minY, maxY ) =
            if cfg.zoomMin && rawMax > 0.0 then
                let
                    spanVal =
                        max 4.0 (rawMax - rawMin)

                    padVal =
                        toFloat (max 2 (ceiling (spanVal * 0.25)))

                    lo =
                        max 0.0 (toFloat (floor (rawMin - padVal)))

                    hi =
                        toFloat (ceiling (rawMax + padVal))
                in
                ( lo, max (lo + 4.0) hi )

            else
                ( 0.0, niceIntUpperBound rawMax )

        rangeY =
            max 1.0 (maxY - minY)

        count =
            List.length cfg.points

        xFor idx =
            if count <= 1 then
                padLeft + plotW / 2.0

            else
                padLeft + (toFloat idx / toFloat (count - 1)) * plotW

        yFor val =
            padTop + plotH - (clamp 0.0 rangeY (val - minY) / rangeY) * plotH

        coords =
            List.indexedMap
                (\idx pt ->
                    { idx = idx
                    , x = xFor idx
                    , y = yFor pt.value
                    , pt = pt
                    }
                )
                cfg.points

        linePath =
            case coords of
                [] ->
                    ""

                first :: rest ->
                    "M "
                        ++ fmtCoord first.x
                        ++ " "
                        ++ fmtCoord first.y
                        ++ String.concat
                            (List.map (\c -> " L " ++ fmtCoord c.x ++ " " ++ fmtCoord c.y) rest)

        baselineY =
            padTop + plotH

        areaPath =
            case ( List.head coords, List.head (List.reverse coords) ) of
                ( Just first, Just last ) ->
                    linePath
                        ++ " L "
                        ++ fmtCoord last.x
                        ++ " "
                        ++ fmtCoord baselineY
                        ++ " L "
                        ++ fmtCoord first.x
                        ++ " "
                        ++ fmtCoord baselineY
                        ++ " Z"

                _ ->
                    ""

        yTicks =
            [ minY, minY + rangeY / 3.0, minY + (rangeY * 2.0) / 3.0, maxY ]

        xLabelStep =
            max 1 ((count + 5) // 6)

        showDots =
            count <= 35
    in
    Svg.svg
        [ SvgAttr.class "chart-svg"
        , SvgAttr.viewBox ("0 0 " ++ fmtCoord width ++ " " ++ fmtCoord height)
        ]
        [ Svg.defs []
            [ Svg.linearGradient
                [ SvgAttr.id cfg.gradientId
                , SvgAttr.x1 "0"
                , SvgAttr.y1 "0"
                , SvgAttr.x2 "0"
                , SvgAttr.y2 "1"
                ]
                [ Svg.stop [ SvgAttr.offset "0%", SvgAttr.stopColor cfg.topColor, SvgAttr.stopOpacity "0.34" ] []
                , Svg.stop [ SvgAttr.offset "75%", SvgAttr.stopColor cfg.bottomColor, SvgAttr.stopOpacity "0.12" ] []
                , Svg.stop [ SvgAttr.offset "100%", SvgAttr.stopColor cfg.bottomColor, SvgAttr.stopOpacity "0.02" ] []
                ]
            ]
        , Svg.g []
            (List.map
                (\tick ->
                    let
                        yPos =
                            yFor tick
                    in
                    Svg.g []
                        [ Svg.line
                            [ SvgAttr.class "chart-grid-line"
                            , SvgAttr.x1 (fmtCoord padLeft)
                            , SvgAttr.y1 (fmtCoord yPos)
                            , SvgAttr.x2 (fmtCoord (width - padRight))
                            , SvgAttr.y2 (fmtCoord yPos)
                            ]
                            []
                        , Svg.text_
                            [ SvgAttr.class "chart-axis-text"
                            , SvgAttr.x (fmtCoord (padLeft - 8.0))
                            , SvgAttr.y (fmtCoord (yPos + 4.0))
                            , SvgAttr.textAnchor "end"
                            ]
                            [ Svg.text (formatCompactInt (round tick)) ]
                        ]
                )
                yTicks
            )
        , if count >= 2 then
            Svg.g []
                [ Svg.path [ SvgAttr.d areaPath, SvgAttr.fill ("url(#" ++ cfg.gradientId ++ ")") ] []
                , Svg.path [ SvgAttr.d linePath, SvgAttr.class cfg.strokeClass ] []
                ]

          else
            Svg.g [] []
        , Svg.g []
            (List.map
                (\c ->
                    let
                        isActive =
                            cfg.hoveredIdx == Just c.idx

                        showLabel =
                            (modBy xLabelStep c.idx == 0) || (c.idx == count - 1)
                    in
                    Svg.g []
                        [ if showLabel then
                            Svg.text_
                                [ SvgAttr.class "chart-axis-text"
                                , SvgAttr.x (fmtCoord c.x)
                                , SvgAttr.y (fmtCoord (height - 10.0))
                                , SvgAttr.textAnchor "middle"
                                ]
                                [ Svg.text (shortDate c.pt.date) ]

                          else
                            Svg.g [] []
                        , if showDots || isActive || count == 1 then
                            Svg.circle
                                [ SvgAttr.cx (fmtCoord c.x)
                                , SvgAttr.cy (fmtCoord c.y)
                                , SvgAttr.r
                                    (if isActive then
                                        "5"

                                     else
                                        "2.8"
                                    )
                                , SvgAttr.class
                                    (if isActive then
                                        "chart-dot active"

                                     else
                                        "chart-dot"
                                    )
                                ]
                                []

                          else
                            Svg.g [] []
                        , Svg.circle
                            [ SvgAttr.cx (fmtCoord c.x)
                            , SvgAttr.cy (fmtCoord c.y)
                            , SvgAttr.r "12"
                            , SvgAttr.fill "transparent"
                            , SvgAttr.cursor "pointer"
                            , onMouseEnter (HoverInsights cfg.chart c.idx)
                            , onMouseLeave ClearHoverInsights
                            ]
                            []
                        ]
                )
                coords
            )
        ]


viewJoinsLeavesSvg : Maybe Int -> List InsightsDailyPoint -> Svg Msg
viewJoinsLeavesSvg hoveredIdx days =
    let
        width =
            540.0

        height =
            215.0

        padLeft =
            48.0

        padRight =
            16.0

        padTop =
            16.0

        padBottom =
            34.0

        plotW =
            width - padLeft - padRight

        plotH =
            height - padTop - padBottom

        baselineY =
            padTop + plotH

        rawMax =
            List.foldl
                (\d m ->
                    max m (max (toFloat (Maybe.withDefault 0 d.joins)) (toFloat (Maybe.withDefault 0 d.leaves)))
                )
                0.0
                days

        maxY =
            niceIntUpperBound rawMax

        count =
            max 1 (List.length days)

        slotW =
            plotW / toFloat count

        barW =
            clamp 1.5 14.0 (slotW * 0.36)

        barGap =
            if slotW >= 8.0 then
                1.5

            else
                0.5

        yFor val =
            padTop + plotH - (clamp 0.0 maxY val / maxY) * plotH

        yTicks =
            [ 0.0, maxY / 3.0, (maxY * 2.0) / 3.0, maxY ]

        xLabelStep =
            max 1 ((count + 5) // 6)
    in
    Svg.svg
        [ SvgAttr.class "chart-svg"
        , SvgAttr.viewBox ("0 0 " ++ fmtCoord width ++ " " ++ fmtCoord height)
        ]
        [ Svg.g []
            (List.map
                (\tick ->
                    let
                        yPos =
                            yFor tick
                    in
                    Svg.g []
                        [ Svg.line
                            [ SvgAttr.class "chart-grid-line"
                            , SvgAttr.x1 (fmtCoord padLeft)
                            , SvgAttr.y1 (fmtCoord yPos)
                            , SvgAttr.x2 (fmtCoord (width - padRight))
                            , SvgAttr.y2 (fmtCoord yPos)
                            ]
                            []
                        , Svg.text_
                            [ SvgAttr.class "chart-axis-text"
                            , SvgAttr.x (fmtCoord (padLeft - 8.0))
                            , SvgAttr.y (fmtCoord (yPos + 4.0))
                            , SvgAttr.textAnchor "end"
                            ]
                            [ Svg.text (formatCompactInt (round tick)) ]
                        ]
                )
                yTicks
            )
        , Svg.g []
            (List.indexedMap
                (\idx day ->
                    let
                        centerX =
                            padLeft + (toFloat idx + 0.5) * slotW

                        joinsVal =
                            toFloat (Maybe.withDefault 0 day.joins)

                        leavesVal =
                            toFloat (Maybe.withDefault 0 day.leaves)

                        joinH =
                            (clamp 0.0 maxY joinsVal / maxY) * plotH

                        leaveH =
                            (clamp 0.0 maxY leavesVal / maxY) * plotH

                        isActive =
                            hoveredIdx == Just idx

                        showLabel =
                            (modBy xLabelStep idx == 0) || (idx == count - 1)
                    in
                    Svg.g []
                        [ if isActive then
                            Svg.rect
                                [ SvgAttr.x (fmtCoord (padLeft + toFloat idx * slotW))
                                , SvgAttr.y (fmtCoord padTop)
                                , SvgAttr.width (fmtCoord slotW)
                                , SvgAttr.height (fmtCoord plotH)
                                , SvgAttr.fill "#e8f3fd"
                                ]
                                []

                          else
                            Svg.g [] []
                        , if joinH > 0.0 then
                            Svg.rect
                                [ SvgAttr.x (fmtCoord (centerX - barGap / 2.0 - barW))
                                , SvgAttr.y (fmtCoord (baselineY - joinH))
                                , SvgAttr.width (fmtCoord barW)
                                , SvgAttr.height (fmtCoord joinH)
                                , SvgAttr.rx "1.5"
                                , SvgAttr.class "chart-bar-join"
                                ]
                                []

                          else
                            Svg.g [] []
                        , if leaveH > 0.0 then
                            Svg.rect
                                [ SvgAttr.x (fmtCoord (centerX + barGap / 2.0))
                                , SvgAttr.y (fmtCoord (baselineY - leaveH))
                                , SvgAttr.width (fmtCoord barW)
                                , SvgAttr.height (fmtCoord leaveH)
                                , SvgAttr.rx "1.5"
                                , SvgAttr.class "chart-bar-leave"
                                ]
                                []

                          else
                            Svg.g [] []
                        , if showLabel then
                            Svg.text_
                                [ SvgAttr.class "chart-axis-text"
                                , SvgAttr.x (fmtCoord centerX)
                                , SvgAttr.y (fmtCoord (height - 10.0))
                                , SvgAttr.textAnchor "middle"
                                ]
                                [ Svg.text (shortDate day.date) ]

                          else
                            Svg.g [] []
                        , Svg.rect
                            [ SvgAttr.x (fmtCoord (padLeft + toFloat idx * slotW))
                            , SvgAttr.y (fmtCoord padTop)
                            , SvgAttr.width (fmtCoord slotW)
                            , SvgAttr.height (fmtCoord plotH)
                            , SvgAttr.fill "transparent"
                            , SvgAttr.cursor "pointer"
                            , onMouseEnter (HoverInsights ChartJoinsLeaves idx)
                            , onMouseLeave ClearHoverInsights
                            ]
                            []
                        ]
                )
                days
            )
        ]


viewTopChannelsCard : InsightsPayload -> Html Msg
viewTopChannelsCard payload =
    let
        unavail =
            payload.metrics.topChannels /= "available"

        maxMsgs =
            List.foldl (\c m -> max m c.messages) 1 payload.topChannels
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Top 10 channels" ]
                , p [ class "card-subtitle" ]
                    [ text "Most active channels by human message volume (channel names resolved on worker)" ]
                ]
            , if unavail then
                span [ class "pill pill-warn" ] [ text "Unavailable" ]

              else
                span [ class "pill pill-neutral" ]
                    [ text (String.fromInt (List.length payload.topChannels) ++ " shown") ]
            ]
        , if unavail then
            div [ class "empty-state" ] [ text "Unavailable — guild_messages intent is disabled." ]

          else if List.isEmpty payload.topChannels then
            div [ class "empty-state" ] [ text "No channel message counts recorded in this window yet." ]

          else
            div [ class "table-scroll" ]
                [ table [ class "data-table" ]
                    [ thead []
                        [ tr []
                            [ th [] [ text "#" ]
                            , th [] [ text "Channel" ]
                            , th [] [ text "Share" ]
                            , th [ class "num" ] [ text "Messages" ]
                            ]
                        ]
                    , tbody []
                        (List.indexedMap (viewTopChannelRow maxMsgs) payload.topChannels)
                    ]
                ]
        ]


viewTopChannelRow : Int -> Int -> InsightsChannelRow -> Html Msg
viewTopChannelRow maxMsgs idx row =
    let
        barPct =
            clamp 2.0 100.0 ((toFloat row.messages / toFloat (max 1 maxMsgs)) * 100.0)
    in
    tr []
        [ td [ class "mono muted" ] [ text (String.fromInt (idx + 1)) ]
        , td []
            [ div [ class "channel-cell" ]
                [ span [ class "channel-name" ] [ text ("#" ++ row.channelName) ]
                , span [ class "mono muted channel-id" ] [ text row.channelId ]
                ]
            ]
        , td [ class "channel-share-col" ]
            [ div [ class "share-row" ]
                [ div [ class "share-track" ]
                    [ div
                        [ class "share-fill"
                        , Html.Attributes.style "width" (formatFixed 1 barPct ++ "%")
                        ]
                        []
                    ]
                , span [ class "mono muted share-pct" ] [ text (formatFixed 1 row.sharePct ++ "%") ]
                ]
            ]
        , td [ class "num kpi-strong" ] [ text (formatInt row.messages) ]
        ]


todoItemMatchesSearch : String -> TodoItem -> Bool
todoItemMatchesSearch needle item =
    if String.isEmpty needle then
        True

    else
        String.contains needle (String.fromInt item.number)
            || String.contains needle ("#" ++ String.fromInt item.number)
            || String.contains needle (String.toLower item.title)
            || String.contains needle (String.toLower item.githubLogin)
            || String.contains needle (String.toLower item.discordId)
            || String.contains needle (String.toLower item.status)
            || String.contains needle (String.toLower item.claimedBy)
            || String.contains needle (String.toLower item.maintainer)
            || String.contains needle (String.toLower item.notes)


todoItemMatchesAssignee : String -> TodoItem -> Bool
todoItemMatchesAssignee filterVal item =
    if String.isEmpty filterVal then
        True

    else if filterVal == "__unassigned__" then
        String.isEmpty item.claimedBy && String.isEmpty item.maintainer

    else
        let
            target =
                String.toLower filterVal
        in
        String.toLower item.claimedBy == target || String.toLower item.maintainer == target


viewSmallAvatar : TodoItem -> Html Msg
viewSmallAvatar item =
    if String.isEmpty item.avatarUrl then
        div [ class "avatar avatar-xs avatar-fallback" ] [ text "?" ]

    else
        img
            [ class "avatar avatar-xs"
            , Html.Attributes.src item.avatarUrl
            , Html.Attributes.alt ""
            ]
            []


statusPill : String -> Html Msg
statusPill status =
    case status of
        "open" ->
            span [ class "pill pill-warn" ] [ text "open" ]

        "draft" ->
            span [ class "pill pill-neutral" ] [ text "draft" ]

        "merged" ->
            span [ class "pill pill-ok" ] [ text "merged" ]

        "closed" ->
            span [ class "pill pill-err" ] [ text "closed" ]

        _ ->
            span [ class "pill pill-neutral" ] [ text "unknown" ]


presetButton : String -> String -> String -> Html Msg
presetButton active key labelText =
    button
        [ type_ "button"
        , class
            (if active == key then
                "preset-btn active"

             else
                "preset-btn"
            )
        , onClick (SelectPreset key)
        ]
        [ text labelText ]


viewLoadedDashboard : Model -> DashboardData -> Html Msg
viewLoadedDashboard model data =
    let
        showSpendBanner =
            data.summary.unattributedSpendUsd > 0.0001 || data.summary.evalRunCount > 0

        evalBreakdownText =
            if data.summary.evalRunCount > 0 then
                ", "
                    ++ formatUsd data.summary.evalSpendUsd
                    ++ " across "
                    ++ String.fromInt data.summary.evalRunCount
                    ++ " eval/A-B runs."

            else
                "."
    in
    div []
        [ viewHeroPanel data
        , if showSpendBanner then
            div [ class "banner banner-info" ]
                [ span []
                    [ text
                        ("Total spend ("
                            ++ formatUsd data.summary.totalSpendUsd
                            ++ ") covers all "
                            ++ data.serviceName
                            ++ " spans in this window; "
                            ++ formatUsd data.summary.attributedSpendUsd
                            ++ " matched real reviews directly"
                            ++ evalBreakdownText
                        )
                    ]
                ]

          else
            text ""
        , viewDailySpendCard model.hoveredDayIndex data.dailySpend
        , viewCostPerPrCard model.prFilter data.costPerPr
        , viewEvalCostPerPrCard model.prFilter data.summary data.evalCostPerPr
        , viewRecentReviewsCard data.recentReviews
        , viewDatasetCard data.dataset
        ]



-- HERO PANEL ("PR reviews" with 3 KPI cards)


viewHeroPanel : DashboardData -> Html Msg
viewHeroPanel data =
    let
        s =
            data.summary

        d =
            data.dataset

        reliabilityMain =
            if s.reviewCount == 0 then
                "—"

            else
                formatPercent s.successRatePct

        reliabilitySub =
            if s.reviewCount == 0 then
                "No reviews in selected range"

            else
                String.fromInt s.successCount
                    ++ " / "
                    ++ String.fromInt s.reviewCount
                    ++ " completed without error · "
                    ++ formatPercent s.errorRatePct
                    ++ " error rate"

        feedbackRow =
            case d.approvalRatePct of
                Just pct ->
                    div [ class "kpi-sub-secondary" ]
                        [ span [] [ text "Maintainer approval:" ]
                        , span [ class "kpi-strong" ] [ text (formatPercent pct) ]
                        , span [ class "muted" ]
                            [ text
                                ("("
                                    ++ String.fromInt d.positiveFeedbackCount
                                    ++ " approved / "
                                    ++ String.fromInt d.negativeFeedbackCount
                                    ++ " corrected)"
                                )
                            ]
                        ]

                Nothing ->
                    if d.available then
                        div [ class "kpi-sub-secondary" ]
                            [ span []
                                [ text
                                    ("Feedback dataset: "
                                        ++ String.fromInt d.caseCount
                                        ++ " cases ("
                                        ++ String.fromInt d.feedbackCaseCount
                                        ++ " maintainer)"
                                    )
                                ]
                            ]

                    else
                        div [ class "kpi-sub-secondary" ]
                            [ span [ class "muted" ] [ text "Maintainer feedback dataset unavailable" ] ]
    in
    section [ class "hero-panel" ]
        [ div [ class "hero-header" ]
            [ h2 [ class "hero-title" ] [ text "PR reviews" ]
            , div [ class "hero-meta" ]
                [ span [] [ text (data.range.start ++ " to " ++ data.range.end) ]
                , span [] [ text "·" ]
                , span [] [ text data.repository ]
                ]
            ]
        , div [ class "hero-cards" ]
            [ div [ class "kpi-card" ]
                [ div []
                    [ p [ class "kpi-label" ] [ text "Spend" ]
                    , p [ class "kpi-value" ] [ text (formatUsd s.totalSpendUsd) ]
                    ]
                , div []
                    [ p [ class "kpi-sub" ]
                        [ span [ class "kpi-strong" ] [ text (formatUsd s.avgCostPerReviewUsd) ]
                        , text " avg per review"
                        ]
                    , div [ class "kpi-sub-secondary" ]
                        [ span []
                            [ text
                                (String.fromInt s.reviewCount
                                    ++ " reviews in window"
                                    ++ (if s.evalRunCount > 0 then
                                            " · "
                                                ++ String.fromInt s.evalRunCount
                                                ++ " eval/A-B ("
                                                ++ formatUsd s.evalSpendUsd
                                                ++ ")"

                                        else
                                            ""
                                       )
                                )
                            ]
                        ]
                    ]
                ]
            , div [ class "kpi-card" ]
                [ div []
                    [ p [ class "kpi-label" ]
                        [ span [] [ text "How reliable?" ]
                        , if s.reviewCount > 0 then
                            statusPillFromErrorRate s.errorRatePct

                          else
                            text ""
                        ]
                    , p [ class "kpi-value" ] [ text reliabilityMain ]
                    ]
                , div []
                    [ p [ class "kpi-sub" ] [ text reliabilitySub ]
                    , feedbackRow
                    ]
                ]
            , div [ class "kpi-card" ]
                [ div []
                    [ p [ class "kpi-label" ] [ text "Contributor PRs reviewed" ]
                    , p [ class "kpi-value" ] [ text (String.fromInt s.uniquePrsReviewed) ]
                    ]
                , div []
                    [ p [ class "kpi-sub" ]
                        [ span [ class "kpi-strong" ] [ text (String.fromInt s.reviewCount) ]
                        , text " total review runs"
                        ]
                    , div [ class "kpi-sub-secondary" ]
                        [ span []
                            [ text
                                (if s.reviewCount > 0 then
                                    "Avg duration " ++ formatDuration s.avgDurationMs

                                 else
                                    "Waiting for review traces"
                                )
                            ]
                        ]
                    ]
                ]
            ]
        ]


statusPillFromErrorRate : Float -> Html Msg
statusPillFromErrorRate errRate =
    if errRate <= 5.0 then
        span [ class "pill pill-ok" ] [ text "Healthy" ]

    else if errRate <= 15.0 then
        span [ class "pill pill-warn" ] [ text "Watch" ]

    else
        span [ class "pill pill-err" ] [ text "Elevated errors" ]



-- DAILY SPEND SVG CHART


viewDailySpendCard : Maybe Int -> List DailySpend -> Html Msg
viewDailySpendCard hoveredIdx days =
    let
        hoveredItem =
            hoveredIdx |> Maybe.andThen (\i -> getAt i days)

        totalPeriodSpend =
            List.foldl (\d acc -> acc + d.spendUsd) 0.0 days
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Daily spend trend" ]
                , p [ class "card-subtitle" ]
                    [ text "Service-wide daily LLM spend across the selected date window" ]
                ]
            , case hoveredItem of
                Just day ->
                    div [ class "chart-tooltip" ]
                        [ span [ class "kpi-strong" ] [ text day.date ]
                        , span [] [ text (formatUsd day.spendUsd) ]
                        , span [ class "muted" ] [ text (String.fromInt day.reviewCount ++ " reviews") ]
                        ]

                Nothing ->
                    div [ class "chart-tooltip" ]
                        [ span [ class "muted" ] [ text "Window total:" ]
                        , span [ class "kpi-strong" ] [ text (formatUsd totalPeriodSpend) ]
                        ]
            ]
        , if List.isEmpty days then
            div [ class "empty-state" ] [ text "No daily spend data for this date range." ]

          else
            div [ class "chart-wrap" ] [ viewSpendSvg hoveredIdx days ]
        ]


viewSpendSvg : Maybe Int -> List DailySpend -> Svg Msg
viewSpendSvg hoveredIdx days =
    let
        width =
            860.0

        height =
            235.0

        padLeft =
            60.0

        padRight =
            22.0

        padTop =
            18.0

        padBottom =
            36.0

        plotW =
            width - padLeft - padRight

        plotH =
            height - padTop - padBottom

        rawMax =
            List.foldl (\d m -> max m d.spendUsd) 0.0 days

        maxY =
            if rawMax <= 0.0 then
                1.0

            else
                niceUpperBound rawMax

        count =
            List.length days

        xFor idx =
            if count <= 1 then
                padLeft + plotW / 2.0

            else
                padLeft + (toFloat idx / toFloat (count - 1)) * plotW

        yFor val =
            padTop + plotH - (clamp 0.0 maxY val / maxY) * plotH

        points =
            List.indexedMap
                (\idx day ->
                    { idx = idx
                    , x = xFor idx
                    , y = yFor day.spendUsd
                    , day = day
                    }
                )
                days

        linePath =
            case points of
                [] ->
                    ""

                first :: rest ->
                    "M "
                        ++ fmtCoord first.x
                        ++ " "
                        ++ fmtCoord first.y
                        ++ String.concat
                            (List.map (\pt -> " L " ++ fmtCoord pt.x ++ " " ++ fmtCoord pt.y) rest)

        baselineY =
            padTop + plotH

        areaPath =
            case ( List.head points, List.head (List.reverse points) ) of
                ( Just first, Just last ) ->
                    linePath
                        ++ " L "
                        ++ fmtCoord last.x
                        ++ " "
                        ++ fmtCoord baselineY
                        ++ " L "
                        ++ fmtCoord first.x
                        ++ " "
                        ++ fmtCoord baselineY
                        ++ " Z"

                _ ->
                    ""

        yTicks =
            [ 0.0, maxY / 3.0, (maxY * 2.0) / 3.0, maxY ]

        xLabelStep =
            max 1 ((count + 6) // 7)
    in
    Svg.svg
        [ SvgAttr.class "chart-svg"
        , SvgAttr.viewBox ("0 0 " ++ fmtCoord width ++ " " ++ fmtCoord height)
        ]
        [ Svg.defs []
            [ Svg.linearGradient
                [ SvgAttr.id "ariaSpendFill"
                , SvgAttr.x1 "0"
                , SvgAttr.y1 "0"
                , SvgAttr.x2 "0"
                , SvgAttr.y2 "1"
                ]
                [ Svg.stop [ SvgAttr.offset "0%", SvgAttr.stopColor "#5aa9e6", SvgAttr.stopOpacity "0.42" ] []
                , Svg.stop [ SvgAttr.offset "70%", SvgAttr.stopColor "#a3d3ff", SvgAttr.stopOpacity "0.14" ] []
                , Svg.stop [ SvgAttr.offset "100%", SvgAttr.stopColor "#a3d3ff", SvgAttr.stopOpacity "0.02" ] []
                ]
            ]
        , Svg.g []
            (List.map
                (\tick ->
                    let
                        yPos =
                            yFor tick
                    in
                    Svg.g []
                        [ Svg.line
                            [ SvgAttr.class "chart-grid-line"
                            , SvgAttr.x1 (fmtCoord padLeft)
                            , SvgAttr.y1 (fmtCoord yPos)
                            , SvgAttr.x2 (fmtCoord (width - padRight))
                            , SvgAttr.y2 (fmtCoord yPos)
                            ]
                            []
                        , Svg.text_
                            [ SvgAttr.class "chart-axis-text"
                            , SvgAttr.x (fmtCoord (padLeft - 10.0))
                            , SvgAttr.y (fmtCoord (yPos + 4.0))
                            , SvgAttr.textAnchor "end"
                            ]
                            [ Svg.text (formatUsdShort tick) ]
                        ]
                )
                yTicks
            )
        , if count >= 2 then
            Svg.g []
                [ Svg.path [ SvgAttr.d areaPath, SvgAttr.fill "url(#ariaSpendFill)" ] []
                , Svg.path [ SvgAttr.d linePath, SvgAttr.class "chart-line" ] []
                ]

          else
            Svg.g [] []
        , Svg.g []
            (List.map
                (\pt ->
                    let
                        isActive =
                            hoveredIdx == Just pt.idx

                        showLabel =
                            (modBy xLabelStep pt.idx == 0) || (pt.idx == count - 1)
                    in
                    Svg.g []
                        [ if showLabel then
                            Svg.text_
                                [ SvgAttr.class "chart-axis-text"
                                , SvgAttr.x (fmtCoord pt.x)
                                , SvgAttr.y (fmtCoord (height - 10.0))
                                , SvgAttr.textAnchor "middle"
                                ]
                                [ Svg.text (shortDate pt.day.date) ]

                          else
                            Svg.g [] []
                        , Svg.circle
                            [ SvgAttr.cx (fmtCoord pt.x)
                            , SvgAttr.cy (fmtCoord pt.y)
                            , SvgAttr.r
                                (if isActive then
                                    "5.5"

                                 else
                                    "3.5"
                                )
                            , SvgAttr.class
                                (if isActive then
                                    "chart-dot active"

                                 else
                                    "chart-dot"
                                )
                            ]
                            []
                        , Svg.circle
                            [ SvgAttr.cx (fmtCoord pt.x)
                            , SvgAttr.cy (fmtCoord pt.y)
                            , SvgAttr.r "14"
                            , SvgAttr.fill "transparent"
                            , SvgAttr.cursor "pointer"
                            , onMouseEnter (HoverDay pt.idx)
                            , onMouseLeave ClearHoverDay
                            ]
                            []
                        ]
                )
                points
            )
        ]



-- COST PER PR TABLE


viewCostPerPrCard : String -> List PrCostRow -> Html Msg
viewCostPerPrCard filterText rows =
    let
        needle =
            String.toLower (String.trim filterText)

        filtered =
            if String.isEmpty needle then
                rows

            else
                List.filter
                    (\r ->
                        String.contains needle (String.fromInt r.prNumber)
                            || String.contains needle (String.toLower (String.join " " r.models))
                    )
                    rows

        showEvalCol =
            List.any (\r -> r.evalRunCount > 0) filtered
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Cost per PR" ]
                , p [ class "card-subtitle" ]
                    [ text "Real Discord PR reviews grouped by pull request (excludes eval-* / A-B replays)" ]
                ]
            , input
                [ class "search-input"
                , type_ "search"
                , placeholder "Filter by PR # or model..."
                , value filterText
                , onInput PrFilterChanged
                ]
                []
            ]
        , if List.isEmpty filtered then
            div [ class "empty-state" ] [ text "No matching PR reviews in this date range." ]

          else
            div [ class "table-scroll" ]
                [ table [ class "data-table" ]
                    [ thead []
                        [ tr []
                            ([ th [] [ text "PR" ]
                             , th [ class "num" ] [ text "Reviews" ]
                             , th [ class "num" ] [ text "Attributed Cost" ]
                             ]
                                ++ (if showEvalCol then
                                        [ th [ class "num" ] [ text "Eval/A-B runs" ] ]

                                    else
                                        []
                                   )
                                ++ [ th [] [ text "Model" ]
                                   , th [ class "num" ] [ text "Errors" ]
                                   , th [ class "num" ] [ text "Last Reviewed (UTC)" ]
                                   ]
                            )
                        ]
                    , tbody [] (List.map (viewPrCostRow showEvalCol) filtered)
                    ]
                ]
        ]


viewPrCostRow : Bool -> PrCostRow -> Html Msg
viewPrCostRow showEvalCol row =
    let
        costText =
            if row.attributedReviews > 0 then
                formatUsd row.attributedCostUsd

            else
                "—"

        modelText =
            if List.isEmpty row.models then
                "—"

            else
                String.join ", " (List.take 2 row.models)

        evalCell =
            if showEvalCol then
                [ td [ class "num" ]
                    [ if row.evalRunCount > 0 then
                        span [ class "pill pill-neutral" ] [ text (String.fromInt row.evalRunCount) ]

                      else
                        span [ class "muted" ] [ text "0" ]
                    ]
                ]

            else
                []
    in
    tr []
        ([ td []
            [ a [ href row.prUrl, target "_blank", rel "noopener noreferrer" ]
                [ text ("#" ++ String.fromInt row.prNumber) ]
            ]
         , td [ class "num" ] [ text (String.fromInt row.reviewCount) ]
         , td [ class "num" ]
            [ if row.attributedReviews > 0 then
                span [ class "kpi-strong" ] [ text costText ]

              else
                span [ class "muted" ] [ text costText ]
            ]
         ]
            ++ evalCell
            ++ [ td [] [ span [ class "mono" ] [ text modelText ] ]
               , td [ class "num" ]
                    [ if row.errorCount > 0 then
                        span [ class "pill pill-err" ] [ text (String.fromInt row.errorCount) ]

                      else
                        span [ class "muted" ] [ text "0" ]
                    ]
               , td [ class "num muted" ] [ text (formatTimestamp row.lastReviewedAt) ]
               ]
        )


viewEvalCostPerPrCard : String -> Summary -> List EvalPrCostRow -> Html Msg
viewEvalCostPerPrCard filterText summary rows =
    if List.isEmpty rows then
        text ""

    else
        let
            needle =
                String.toLower (String.trim filterText)

            filtered =
                if String.isEmpty needle then
                    rows

                else
                    List.filter
                        (\r ->
                            String.contains needle (String.fromInt r.prNumber)
                                || String.contains needle (String.toLower (String.join " " r.models))
                        )
                        rows
        in
        section [ class "card" ]
            [ div [ class "card-header" ]
                [ div []
                    [ h3 [ class "card-title" ] [ text "Eval / A-B runs" ]
                    , p [ class "card-subtitle" ]
                        [ text "Nightly lesson A/B and eval-* channel replays, tracked separately from real Discord reviews" ]
                    ]
                , span [ class "pill pill-neutral" ]
                    [ text
                        (String.fromInt summary.evalRunCount
                            ++ " runs · "
                            ++ formatUsd summary.evalSpendUsd
                        )
                    ]
                ]
            , if List.isEmpty filtered then
                div [ class "empty-state" ] [ text "No matching eval / A-B runs in this date range." ]

              else
                div [ class "table-scroll" ]
                    [ table [ class "data-table" ]
                        [ thead []
                            [ tr []
                                [ th [] [ text "PR" ]
                                , th [ class "num" ] [ text "Eval/A-B runs" ]
                                , th [ class "num" ] [ text "Attributed Cost" ]
                                , th [] [ text "Model" ]
                                , th [ class "num" ] [ text "Errors" ]
                                , th [ class "num" ] [ text "Last Run (UTC)" ]
                                ]
                            ]
                        , tbody [] (List.map viewEvalPrCostRow filtered)
                        ]
                    ]
            ]


viewEvalPrCostRow : EvalPrCostRow -> Html Msg
viewEvalPrCostRow row =
    let
        costText =
            if row.attributedRuns > 0 then
                formatUsd row.attributedCostUsd

            else
                "—"

        modelText =
            if List.isEmpty row.models then
                "—"

            else
                String.join ", " (List.take 2 row.models)
    in
    tr []
        [ td []
            [ a [ href row.prUrl, target "_blank", rel "noopener noreferrer" ]
                [ text ("#" ++ String.fromInt row.prNumber) ]
            ]
        , td [ class "num" ] [ text (String.fromInt row.evalRunCount) ]
        , td [ class "num" ]
            [ if row.attributedRuns > 0 then
                span [ class "kpi-strong" ] [ text costText ]

              else
                span [ class "muted" ] [ text costText ]
            ]
        , td [] [ span [ class "mono" ] [ text modelText ] ]
        , td [ class "num" ]
            [ if row.errorCount > 0 then
                span [ class "pill pill-err" ] [ text (String.fromInt row.errorCount) ]

              else
                span [ class "muted" ] [ text "0" ]
            ]
        , td [ class "num muted" ] [ text (formatTimestamp row.lastRunAt) ]
        ]



-- RECENT REVIEWS LIST


viewRecentReviewsCard : List RecentReview -> Html Msg
viewRecentReviewsCard reviews =
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Recent reviews" ]
                , p [ class "card-subtitle" ]
                    [ text "Latest aria-pr-review runs with cost, model, duration, and status" ]
                ]
            , span [ class "pill pill-neutral" ] [ text (String.fromInt (List.length reviews) ++ " shown") ]
            ]
        , if List.isEmpty reviews then
            div [ class "empty-state" ] [ text "No review runs recorded in this date window." ]

          else
            div [ class "table-scroll" ]
                [ table [ class "data-table" ]
                    [ thead []
                        [ tr []
                            [ th [] [ text "PR" ]
                            , th [] [ text "Time (UTC)" ]
                            , th [ class "num" ] [ text "Cost" ]
                            , th [] [ text "Model" ]
                            , th [ class "num" ] [ text "Duration" ]
                            , th [] [ text "Status" ]
                            ]
                        ]
                    , tbody [] (List.map viewRecentReviewRow reviews)
                    ]
                ]
        ]


viewRecentReviewRow : RecentReview -> Html Msg
viewRecentReviewRow rev =
    let
        prCell =
            case rev.prNumber of
                Just num ->
                    a [ href rev.prUrl, target "_blank", rel "noopener noreferrer" ]
                        [ text ("#" ++ String.fromInt num) ]

                Nothing ->
                    span [ class "muted" ] [ text "—" ]

        costCell =
            case rev.costUsd of
                Just amount ->
                    span [ class "kpi-strong" ] [ text (formatUsd amount) ]

                Nothing ->
                    span [ class "muted" ] [ text "—" ]

        modelCell =
            if String.isEmpty rev.model then
                span [ class "muted" ] [ text "—" ]

            else
                span [ class "pill pill-neutral mono" ] [ text rev.model ]
    in
    tr []
        [ td [] [ prCell ]
        , td [ class "muted" ] [ text (formatTimestamp rev.timestamp) ]
        , td [ class "num" ] [ costCell ]
        , td [] [ modelCell ]
        , td [ class "num" ] [ text (formatDuration rev.durationMs) ]
        , td [] [ viewReviewStatusPill rev ]
        ]


viewReviewStatusPill : RecentReview -> Html Msg
viewReviewStatusPill rev =
    let
        lowVerdict =
            String.toLower (String.trim rev.verdict)
    in
    if rev.status == "error" then
        span [ class "pill pill-err" ] [ text "error" ]

    else if lowVerdict == "looks good" then
        span [ class "pill pill-ok" ] [ text "looks good" ]

    else if lowVerdict == "needs work" then
        span [ class "pill pill-warn" ] [ text "needs work" ]

    else if String.contains "standards" lowVerdict then
        span [ class "pill pill-err" ] [ text rev.verdict ]

    else if not (String.isEmpty rev.verdict) then
        span [ class "pill pill-neutral" ] [ text rev.verdict ]

    else
        span [ class "pill pill-ok" ] [ text "ok" ]



-- FEEDBACK / DATASET PANEL


viewDatasetCard : DatasetStats -> Html Msg
viewDatasetCard ds =
    let
        approvalDisplay =
            case ds.approvalRatePct of
                Just pct ->
                    formatPercent pct

                Nothing ->
                    "—"
    in
    section [ class "card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Feedback & dataset" ]
                , p [ class "card-subtitle" ]
                    [ text (ds.datasetName ++ " · revision " ++ String.fromInt ds.revision) ]
                ]
            , if ds.available then
                span [ class "pill pill-neutral" ] [ text (String.fromInt ds.caseCount ++ " total cases") ]

              else
                span [ class "pill pill-warn" ] [ text "Unavailable" ]
            ]
        , if not ds.available then
            div [ class "banner banner-error" ]
                [ text
                    (if String.isEmpty ds.error then
                        "Could not load the Lens review dataset."

                     else
                        ds.error
                    )
                ]

          else
            div []
                [ div [ class "stat-strip" ]
                    [ miniStat "Total cases" (String.fromInt ds.caseCount)
                    , miniStat "Maintainer feedback" (String.fromInt ds.feedbackCaseCount)
                    , miniStat "Seed cases" (String.fromInt ds.seedCaseCount)
                    , miniStat "Maintainer approval" approvalDisplay
                    ]
                , div [ class "kind-pills" ]
                    [ span [ class "pill pill-neutral" ]
                        [ text ("pr_review: " ++ String.fromInt ds.kindCounts.prReview) ]
                    , span [ class "pill pill-neutral" ]
                        [ text ("recheck: " ++ String.fromInt ds.kindCounts.recheck) ]
                    , span [ class "pill pill-neutral" ]
                        [ text ("followup: " ++ String.fromInt ds.kindCounts.followup) ]
                    , span [ class "pill pill-neutral" ]
                        [ text ("planner: " ++ String.fromInt ds.kindCounts.planner) ]
                    ]
                , if List.isEmpty ds.recentCases then
                    div [ class "empty-state" ] [ text "No dataset cases found yet." ]

                  else
                    div [ class "case-list" ] (List.map viewDatasetCase ds.recentCases)
                ]
        ]


miniStat : String -> String -> Html Msg
miniStat labelText valueText =
    div [ class "mini-stat" ]
        [ p [ class "mini-stat-label" ] [ text labelText ]
        , p [ class "mini-stat-value" ] [ text valueText ]
        ]


viewDatasetCase : DatasetCase -> Html Msg
viewDatasetCase item =
    let
        polarityBadge =
            case item.polarity of
                "positive" ->
                    span [ class "pill pill-ok" ] [ text "approved" ]

                "negative" ->
                    span [ class "pill pill-warn" ] [ text "correction" ]

                "seed" ->
                    span [ class "pill pill-neutral" ] [ text "seed" ]

                _ ->
                    span [ class "pill pill-neutral" ] [ text "feedback" ]

        displayShortId =
            if String.isEmpty (String.trim item.shortId) then
                shortCaseId item.caseId

            else
                item.shortId

        cleanSummary =
            let
                trimmed =
                    String.trim item.summary
            in
            if String.isEmpty trimmed || trimmed == item.caseId || trimmed == displayShortId then
                ""

            else
                trimmed
        showPreview =
            let
                trimmedPreview =
                    String.trim item.expectedPreview
            in
            not (String.isEmpty trimmedPreview)
                && String.toLower trimmedPreview
                /= String.toLower cleanSummary
    in
    div [ class "case-item" ]
        [ div [ class "case-top" ]
            [ div [ class "case-ident" ]
                [ span [ class "case-id-chip" ] [ text displayShortId ]
                , case item.prNumber of
                    Just num ->
                        a [ class "case-pr-link", href item.prUrl, target "_blank", rel "noopener noreferrer" ]
                            [ text ("PR #" ++ String.fromInt num) ]

                    Nothing ->
                        text ""
                , if not (String.isEmpty cleanSummary) then
                    span [ class "case-title" ] [ text cleanSummary ]

                  else
                    text ""
                ]
            , div [ class "case-tags" ]
                [ span [ class "pill pill-neutral" ] [ text item.kind ]
                , polarityBadge
                ]
            ]
        , if showPreview then
            p [ class "case-preview" ] [ text item.expectedPreview ]

          else
            text ""
        ]


shortCaseId : String -> String
shortCaseId rawId =
    let
        trimmed =
            String.trim rawId
    in
    if String.length trimmed > 12 then
        String.left 8 trimmed

    else
        trimmed



-- FORMATTING & DATE HELPERS


formatUsd : Float -> String
formatUsd amount =
    let
        safe =
            if amount < 0 then
                0

            else
                amount
    in
    if safe > 0 && safe < 0.01 then
        "$" ++ formatFixed 4 safe

    else
        "$" ++ formatFixed 2 safe


formatUsdShort : Float -> String
formatUsdShort amount =
    if amount >= 100 then
        "$" ++ String.fromInt (round amount)

    else if amount >= 1 || amount == 0 then
        "$" ++ formatFixed 2 amount

    else
        "$" ++ formatFixed 3 amount


formatPercent : Float -> String
formatPercent pct =
    formatFixed 1 pct ++ "%"


formatFixed : Int -> Float -> String
formatFixed decimals value =
    let
        factor =
            toFloat (10 ^ decimals)

        scaled =
            round (value * factor)

        absScaled =
            abs scaled

        whole =
            absScaled // (10 ^ decimals)

        frac =
            modBy (10 ^ decimals) absScaled

        sign =
            if scaled < 0 then
                "-"

            else
                ""
    in
    sign ++ String.fromInt whole ++ "." ++ String.padLeft decimals '0' (String.fromInt frac)


formatDuration : Float -> String
formatDuration ms =
    if ms < 1000 then
        String.fromInt (round ms) ++ "ms"

    else
        let
            totalSec =
                ms / 1000.0
        in
        if totalSec < 60.0 then
            formatFixed 1 totalSec ++ "s"

        else
            let
                mins =
                    floor (totalSec / 60.0)

                remSec =
                    round (totalSec - toFloat (mins * 60))
            in
            String.fromInt mins ++ "m " ++ String.fromInt remSec ++ "s"


formatTimestamp : String -> String
formatTimestamp iso =
    let
        cleaned =
            iso
                |> String.replace "T" " "
                |> String.replace "Z" ""
    in
    String.left 16 cleaned


shortDate : String -> String
shortDate isoDate =
    if String.length isoDate >= 10 then
        String.slice 5 10 isoDate

    else
        isoDate


fmtCoord : Float -> String
fmtCoord x =
    formatFixed 1 x


niceUpperBound : Float -> Float
niceUpperBound raw =
    let
        padded =
            raw * 1.15
    in
    if padded <= 0.1 then
        0.1

    else if padded <= 0.5 then
        0.5

    else if padded <= 1.0 then
        1.0

    else if padded <= 5.0 then
        toFloat (ceiling padded)

    else if padded <= 25.0 then
        toFloat (ceiling (padded / 5.0) * 5)

    else if padded <= 100.0 then
        toFloat (ceiling (padded / 10.0) * 10)

    else
        toFloat (ceiling (padded / 50.0) * 50)


niceIntUpperBound : Float -> Float
niceIntUpperBound raw =
    let
        padded =
            raw * 1.15
    in
    if padded <= 3.0 then
        3.0

    else if padded <= 12.0 then
        toFloat (ceiling (padded / 3.0) * 3)

    else if padded <= 60.0 then
        toFloat (ceiling (padded / 10.0) * 10)

    else if padded <= 300.0 then
        toFloat (ceiling (padded / 30.0) * 30)

    else if padded <= 1500.0 then
        toFloat (ceiling (padded / 150.0) * 150)

    else
        toFloat (ceiling (padded / 500.0) * 500)


formatInt : Int -> String
formatInt n =
    let
        sign =
            if n < 0 then
                "-"

            else
                ""

        digits =
            String.fromInt (abs n)
    in
    sign ++ insertCommas digits


insertCommas : String -> String
insertCommas digits =
    let
        len =
            String.length digits
    in
    if len <= 3 then
        digits

    else
        insertCommas (String.left (len - 3) digits) ++ "," ++ String.right 3 digits


formatSignedInt : Int -> String
formatSignedInt n =
    if n > 0 then
        "+" ++ formatInt n

    else
        formatInt n


formatCompactInt : Int -> String
formatCompactInt n =
    if abs n >= 10000 then
        formatFixed 1 (toFloat n / 1000.0) ++ "k"

    else
        formatInt n


getAt : Int -> List a -> Maybe a
getAt targetIdx items =
    items
        |> List.drop targetIdx
        |> List.head


viewContributors : Model -> Html Msg
viewContributors model =
    case model.contributors of
        ContributorsIdle ->
            div [ class "loading-state" ] [ text "Loading contributors..." ]

        ContributorsLoading ->
            div [ class "loading-state" ] [ text "Loading contributors..." ]

        ContributorsRestarting state ->
            viewWorkerRestarting "Contributors" "Identity & Activity" state

        ContributorsFailed errMsg ->
            div [ class "banner banner-error" ]
                [ span [] [ text errMsg ]
                , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Retry" ]
                ]

        ContributorsLoaded payload ->
            viewContributorsLoaded model payload


viewContributorsLoaded : Model -> ContributorsPayload -> Html Msg
viewContributorsLoaded model payload =
    let
        needle =
            String.toLower (String.trim model.contributorsFilter)

        visibleContributors =
            payload.contributors

        filteredCandidates =
            payload.candidates
                |> List.filter (\c -> c.score > 0 && hasPositiveEvidence c.evidence)
                |> List.filter (candidateMatchesSearch needle)
                |> sortCandidates model.contributorsSortDesc

        cardMonth =
            String.trim model.contributorsCardMonth

        cardUrl =
            if String.isEmpty cardMonth then
                "/api/contributors/card.png?n=8&download=1"

            else
                "/api/contributors/card.png?month=" ++ cardMonth ++ "&n=8&download=1"

        cardDownloadName =
            if String.isEmpty cardMonth then
                "litellm-top-contributors.png"

            else
                "litellm-top-contributors-" ++ cardMonth ++ ".png"
    in
    div []
        [ section [ class "hero-panel hero-panel-compact" ]
            [ div [ class "hero-header" ]
                [ h2 [ class "hero-title" ] [ text "Contributors" ]
                , div [ class "contributors-card-actions" ]
                    [ div [ class "hero-meta" ]
                        [ span [] [ text payload.repository ]
                        , span [] [ text "·" ]
                        , span [] [ text "Discord & GitHub Identity" ]
                        ]
                    , input
                        [ class "filter-select contributors-card-month"
                        , type_ "month"
                        , value model.contributorsCardMonth
                        , onInput ContributorsCardMonthChanged
                        , title "UTC month for Top Contributors card"
                        ]
                        []
                    , a
                        [ class "btn btn-primary contributors-card-download"
                        , href cardUrl
                        , attribute "download" cardDownloadName
                        , title "Download monthly Top Contributors PNG card"
                        ]
                        [ text "Download card" ]
                    ]
                ]
            , div [ class "hero-cards hero-cards-4" ]
                [ todoKpi "Contributors" (String.fromInt payload.summary.total) "Tracked contributor records"
                , todoKpi "Mapped" (String.fromInt payload.summary.mapped) "Linked to a GitHub login"
                , todoKpi "Active (30d)" (String.fromInt payload.summary.active30d) "GitHub or Discord activity in 30d"
                , todoKpi "Low-Confidence" (String.fromInt payload.summary.lowConfidenceCandidates) "Pending identity candidates"
                ]
            ]
        , if not payload.available then
            div [ class "banner banner-error" ]
                [ text
                    (if String.isEmpty payload.detail then
                        "Contributor database is not configured."

                     else
                        payload.detail
                    )
                ]

          else
            text ""
        , section [ class "card" ]
            [ div [ class "contributors-toolbar" ]
                [ div [ class "preset-group" ]
                    [ button
                        [ type_ "button"
                        , class
                            (if model.contributorsViewMode == ViewAllContributors then
                                "preset-btn active"

                             else
                                "preset-btn"
                            )
                        , onClick (SelectContributorsViewMode ViewAllContributors)
                        ]
                        [ text ("Contributors (" ++ String.fromInt payload.total ++ ")") ]
                    , button
                        [ type_ "button"
                        , class
                            (if model.contributorsViewMode == ViewLowConfidenceCandidates then
                                "preset-btn active"

                             else
                                "preset-btn"
                            )
                        , onClick (SelectContributorsViewMode ViewLowConfidenceCandidates)
                        ]
                        [ text ("Low-Confidence Candidates (" ++ String.fromInt (List.length filteredCandidates) ++ ")") ]
                    ]
                , div [ class "contributors-filters" ]
                    [ if model.contributorsViewMode == ViewAllContributors then
                        div [ class "preset-group" ]
                            [ button
                                [ type_ "button"
                                , class
                                    (if model.contributorsLinkFilter == LinkAll then
                                        "preset-btn active"

                                     else
                                        "preset-btn"
                                    )
                                , onClick (SelectContributorsLinkFilter LinkAll)
                                ]
                                [ text "All" ]
                            , button
                                [ type_ "button"
                                , class
                                    (if model.contributorsLinkFilter == LinkDiscordMapped then
                                        "preset-btn active"

                                     else
                                        "preset-btn"
                                    )
                                , onClick (SelectContributorsLinkFilter LinkDiscordMapped)
                                ]
                                [ text "Discord-mapped" ]
                            , button
                                [ type_ "button"
                                , class
                                    (if model.contributorsLinkFilter == LinkGithubOnly then
                                        "preset-btn active"

                                     else
                                        "preset-btn"
                                    )
                                , onClick (SelectContributorsLinkFilter LinkGithubOnly)
                                ]
                                [ text "GitHub-only" ]
                            ]

                      else
                        text ""
                    , input
                        [ class "filter-input"
                        , type_ "search"
                        , placeholder "Filter by Discord name, ID, or GitHub login..."
                        , value model.contributorsFilter
                        , onInput ContributorsFilterChanged
                        ]
                        []
                    , if model.contributorsViewMode == ViewAllContributors then
                        select
                            [ class "filter-select"
                            , value model.contributorsTierFilter
                            , onInput ContributorsTierFilterChanged
                            ]
                            [ option [ value "", selected (model.contributorsTierFilter == "") ] [ text "All tiers" ]
                            , option [ value "core", selected (model.contributorsTierFilter == "core") ] [ text "Core" ]
                            , option [ value "active", selected (model.contributorsTierFilter == "active") ] [ text "Active" ]
                            , option [ value "new", selected (model.contributorsTierFilter == "new") ] [ text "New" ]
                            , option [ value "dormant", selected (model.contributorsTierFilter == "dormant") ] [ text "Dormant" ]
                            ]

                      else
                        text ""
                    , if model.contributorsViewMode == ViewAllContributors then
                        select
                            [ class "filter-select"
                            , value model.contributorsSourceFilter
                            , onInput ContributorsSourceFilterChanged
                            ]
                            [ option [ value "", selected (model.contributorsSourceFilter == "") ] [ text "All sources" ]
                            , option [ value "verified_oauth", selected (model.contributorsSourceFilter == "verified_oauth") ] [ text "Verified OAuth" ]
                            , option [ value "manual", selected (model.contributorsSourceFilter == "manual") ] [ text "Manual" ]
                            , option [ value "inferred", selected (model.contributorsSourceFilter == "inferred") ] [ text "Inferred" ]
                            , option [ value "github_only", selected (model.contributorsSourceFilter == "github_only") ] [ text "GitHub only" ]
                            , option [ value "unmapped", selected (model.contributorsSourceFilter == "unmapped") ] [ text "Unmapped" ]
                            ]

                      else
                        text ""
                    ]
                ]
            , if model.contributorsViewMode == ViewAllContributors then
                viewContributorsRoleBar model payload

              else
                text ""
            , case model.contributorsViewMode of
                ViewAllContributors ->
                    div []
                        [ viewContributorsTable model visibleContributors payload.available
                        , viewContributorsPagination model payload
                        ]

                ViewLowConfidenceCandidates ->
                    viewCandidatesTable model filteredCandidates payload.available
            ]
        ]


viewContributorsRoleBar : Model -> ContributorsPayload -> Html Msg
viewContributorsRoleBar model payload =
    let
        counts =
            payload.summary.byRole

        roleOption valueKey labelText countVal =
            button
                [ type_ "button"
                , class
                    (if model.contributorsRoleFilter == valueKey then
                        "preset-btn active"

                     else
                        "preset-btn"
                    )
                , onClick (SelectContributorsRoleFilter valueKey)
                ]
                [ text labelText
                , span [ class "role-filter-count mono" ] [ text (" " ++ String.fromInt countVal) ]
                ]
    in
    div [ class "contributors-role-bar" ]
        [ span [ class "contributors-role-label" ] [ text "Role" ]
        , div [ class "preset-group" ]
            [ roleOption "" "All" payload.summary.total
            , roleOption "contributor" "Contributor" counts.contributor
            , roleOption "oss_champion" "OSS Champion" counts.ossChampion
            , roleOption "agent_builder" "Agent Builder" counts.agentBuilder
            , roleOption "provider_wizard" "Provider Wizard" counts.providerWizard
            ]
        , if model.contributorsRefreshing then
            span [ class "contributors-updating mono" ] [ text "Updating..." ]

          else
            text ""
        ]


viewContributorsPagination : Model -> ContributorsPayload -> Html Msg
viewContributorsPagination model payload =
    let
        shouldShow =
            payload.available && (payload.totalPages > 1 || (payload.page > 1 && payload.total > 0))

        shownCount =
            List.length payload.contributors

        startIdx =
            ((payload.page - 1) * payload.pageSize) + 1

        endIdx =
            min payload.total (startIdx + shownCount - 1)

        summaryText =
            if shownCount > 0 then
                "Showing "
                    ++ String.fromInt startIdx
                    ++ "–"
                    ++ String.fromInt endIdx
                    ++ " of "
                    ++ String.fromInt payload.total

            else
                "Showing 0 of " ++ String.fromInt payload.total

        totalPagesDisplay =
            max 1 payload.totalPages

        canPrev =
            payload.page > 1 && not model.contributorsRefreshing

        canNext =
            payload.hasMore && payload.page < payload.totalPages && not model.contributorsRefreshing
    in
    if not shouldShow then
        text ""

    else
        div [ class "contributors-pagination" ]
            [ div [ class "pagination-summary mono" ] [ text summaryText ]
            , div [ class "pagination-controls" ]
                [ button
                    [ type_ "button"
                    , class "btn btn-ghost btn-compact"
                    , disabled (not canPrev)
                    , onClick (SelectContributorsPage (max 1 (payload.page - 1)))
                    ]
                    [ text "Previous" ]
                , span [ class "pagination-page mono" ]
                    [ text ("Page " ++ String.fromInt payload.page ++ " of " ++ String.fromInt totalPagesDisplay) ]
                , button
                    [ type_ "button"
                    , class "btn btn-ghost btn-compact"
                    , disabled (not canNext)
                    , onClick (SelectContributorsPage (payload.page + 1))
                    ]
                    [ text "Next" ]
                ]
            ]


viewContributorsTable : Model -> List ContributorRow -> Bool -> Html Msg
viewContributorsTable model rows available =
    if not available then
        viewTodoEmpty "Contributors appear once the dashboard can reach Aria or the contributor database."

    else if List.isEmpty rows then
        viewTodoEmpty "No contributors match the current filters."

    else
        div [ class "table-wrap" ]
            [ table [ class "data-table" ]
                [ thead []
                    [ tr []
                        [ viewSortableTh model SortDiscordName "Discord" "Discord display name and handle (tagged 'left server' when resolved via user profile after leaving the guild)"
                        , viewSortableTh model SortGithubLogin "GitHub" "Linked GitHub account"
                        , viewSortableTh model SortConfidence "Mapping" "Identity link source: Verified OAuth, Manual, Inferred (requires positive evidence), GitHub only, or Unmapped"
                        , viewSortableTh model SortMergedPrs "Merged PRs" "Lifetime merged pull requests authored or co-authored in this repository"
                        , viewSortableTh model SortLastContribution "Last Contribution" "Date of most recent GitHub PR or issue activity in this repository"
                        , viewSortableTh model SortActivity30d "30d Activity" "Last 30 days: GitHub contributions (PRs, issues, reviews, comments) and Discord messages / active days"
                        , viewSortableTh model SortTier "Tier" "Core: >=10 merged PRs (or >=5 merged & >=3 in 90d, or >=3 merged & >=5 in 30d). Active: >=1 GH in 90d, >=1 open PR, or >=2 Discord active days in 30d. New: <=2 lifetime PRs/issues and first seen <=30d. Dormant: prior GH activity with no 90d GH or 30d Discord activity."
                        , th [ title "Expand row to inspect detailed 90d metrics and positive identity evidence" ] [ text "Evidence" ]
                        ]
                    ]
                , tbody [] (List.concatMap (viewContributorRowPair model.expandedContributorKey model.contributorPrs) rows)
                ]
            ]


viewSortableTh : Model -> ContributorSortField -> String -> String -> Html Msg
viewSortableTh model field labelText tipText =
    let
        indicator =
            if model.contributorsSortField == field then
                if model.contributorsSortDesc then
                    " ↓"

                else
                    " ↑"

            else
                ""
    in
    th [ title tipText ]
        [ button
            [ type_ "button"
            , class "sort-header-btn"
            , title tipText
            , onClick (SortContributorsBy field)
            ]
            [ text (labelText ++ indicator) ]
        ]


describeTierReason : ContributorMetrics -> String
describeTierReason m =
    case m.activityTier of
        "core" ->
            "Core contributor ("
                ++ String.fromInt m.mergedPrs
                ++ " merged PRs, "
                ++ String.fromInt m.contributions30d
                ++ " GH in 30d, "
                ++ String.fromInt m.contributions90d
                ++ " GH in 90d)"

        "active" ->
            if m.contributions30d > 0 then
                "Active (" ++ String.fromInt m.contributions30d ++ " GH contributions in last 30d)"

            else if m.openPrs > 0 then
                "Active (" ++ String.fromInt m.openPrs ++ " open PRs)"

            else if m.discordActiveDays30d >= 2 then
                "Active ("
                    ++ String.fromInt m.discordMessages30d
                    ++ " Discord msgs across "
                    ++ String.fromInt m.discordActiveDays30d
                    ++ " active days in last 30d)"

            else if m.contributions90d > 0 then
                "Active (" ++ String.fromInt m.contributions90d ++ " GH contributions in last 90d)"

            else
                "Active contributor"

        "dormant" ->
            "Dormant (0 GH contributions in 90d, 0 open PRs, 0 Discord active days in 30d)"

        _ ->
            "New contributor (recently observed, <=2 lifetime PRs/issues)"


viewContributorRowPair : Maybe String -> Dict String ContributorPrsState -> ContributorRow -> List (Html Msg)
viewContributorRowPair expandedKey prsByKey row =
    let
        isExpanded =
            expandedKey == Just row.contributorKey

        m =
            row.metrics

        visibleEvidence =
            nonZeroEvidence row.evidence

        discordLabel =
            if not (String.isEmpty row.discordDisplayName) then
                row.discordDisplayName

            else if not (String.isEmpty row.discordUsername) then
                "@" ++ row.discordUsername

            else
                case row.discordUserId of
                    Just did ->
                        "Discord #" ++ did

                    Nothing ->
                        "GitHub only"

        discordSub =
            if not (String.isEmpty row.discordUsername) && row.discordUsername /= row.discordDisplayName then
                "@" ++ row.discordUsername

            else
                case row.discordUserId of
                    Just did ->
                        "ID " ++ did

                    Nothing ->
                        "No Discord link"

        lastContribText =
            if String.isEmpty m.lastContributionAt then
                "—"

            else
                String.left 10 m.lastContributionAt

        activity30dLabel =
            String.fromInt m.contributions30d
                ++ " GH · "
                ++ String.fromInt m.discordMessages30d
                ++ " msg"

        activitySub =
            if m.contributions30d == 0 && m.contributions90d > 0 then
                "90d: " ++ String.fromInt m.contributions90d ++ " GH"

            else if m.discordActiveDays30d > 0 then
                String.fromInt m.discordActiveDays30d ++ "d active in Discord"

            else
                ""

        activityTooltip =
            "Last 30d: "
                ++ String.fromInt m.contributions30d
                ++ " GitHub contributions (PRs, issues, reviews, comments), "
                ++ String.fromInt m.discordMessages30d
                ++ " Discord messages across "
                ++ String.fromInt m.discordActiveDays30d
                ++ " active days | Last 90d: "
                ++ String.fromInt m.contributions90d
                ++ " GH, "
                ++ String.fromInt m.discordMessages90d
                ++ " Discord messages ("
                ++ String.fromInt m.discordActiveDays90d
                ++ "d)"

        showConfidencePct =
            row.mappingSource == "inferred"

        mainRow =
            tr [ class "contributor-row" ]
                [ td []
                    [ div [ class "contributor-primary" ]
                        [ text discordLabel
                        , if row.discordLeftServer then
                            span [ class "left-server-badge", title "No longer a member of this Discord server" ] [ text "left server" ]

                          else
                            text ""
                        ]
                    , div [ class "contributor-sub mono" ] [ text discordSub ]
                    ]
                , td []
                    [ div [ class "contributor-primary" ]
                        [ case row.githubLogin of
                            Just login ->
                                if String.isEmpty row.githubUrl then
                                    span [ class "mono" ] [ text ("@" ++ login) ]

                                else
                                    a
                                        [ href row.githubUrl
                                        , target "_blank"
                                        , rel "noopener noreferrer"
                                        , class "pr-link mono"
                                        ]
                                        [ text ("@" ++ login) ]

                            Nothing ->
                                span [ class "contributor-sub" ] [ text "Unmapped" ]
                        , if row.isMaintainerOrStaff then
                            span [ class "staff-badge", title "Repository owner, org member, or configured maintainer (flagged, not granted community roles)" ] [ text "staff" ]

                          else
                            text ""
                        ]
                    ]
                , td []
                    [ span [ class ("source-badge source-" ++ row.mappingSource) ]
                        [ text (formatMappingSource row.mappingSource) ]
                    , if showConfidencePct then
                        span [ class "confidence-pct mono" ]
                            [ text (" " ++ formatConfidencePct row.confidence) ]

                      else
                        text ""
                    ]
                , td [ class "mono", title ("Lifetime merged PRs: " ++ String.fromInt m.mergedPrs ++ " (open: " ++ String.fromInt m.openPrs ++ ", closed unmerged: " ++ String.fromInt m.closedUnmergedPrs ++ ")") ]
                    [ text (String.fromInt m.mergedPrs) ]
                , td [ class "mono", title "Most recent GitHub PR or issue contribution date" ]
                    [ text lastContribText ]
                , td [ class "mono", title activityTooltip ]
                    [ div [] [ text activity30dLabel ]
                    , if String.isEmpty activitySub then
                        text ""

                      else
                        div [ class "contributor-sub" ] [ text activitySub ]
                    ]
                , td []
                    [ span
                        [ class ("tier-badge tier-" ++ m.activityTier)
                        , title (describeTierReason m)
                        ]
                        [ text m.activityTier ]
                    , if List.isEmpty m.earnedRoles then
                        text ""

                      else
                        div [ class "contributor-role-tags" ]
                            (List.map viewEarnedRoleBadge m.earnedRoles)
                    ]
                , td []
                    [ button
                        [ type_ "button"
                        , class "btn btn-ghost btn-compact"
                        , onClick (ToggleExpandContributor row.contributorKey)
                        ]
                        [ text
                            (if isExpanded then
                                "Hide"

                             else
                                "Details (" ++ String.fromInt (List.length visibleEvidence) ++ ")"
                            )
                        ]
                    ]
                ]
    in
    if isExpanded then
        [ mainRow
        , tr [ class "evidence-detail-row" ]
            [ td [ colspan 8 ] [ viewContributorDetails (Dict.get row.contributorKey prsByKey) row ] ]
        ]

    else
        [ mainRow ]


viewContributorDetails : Maybe ContributorPrsState -> ContributorRow -> Html Msg
viewContributorDetails maybePrs row =
    let
        m =
            row.metrics

        mergePct =
            String.fromInt (round (m.mergeRate * 100)) ++ "%"

        rolesText =
            if List.isEmpty m.earnedRoles then
                "None"

            else
                String.join ", " (List.map formatRoleLabel m.earnedRoles)
    in
    div [ class "evidence-drawer" ]
        [ div [ class "evidence-metrics-grid" ]
            [ viewMiniMetric "PRs (merged/open/closed)" (String.fromInt m.mergedPrs ++ " / " ++ String.fromInt m.openPrs ++ " / " ++ String.fromInt m.closedUnmergedPrs)
            , viewMiniMetric "Merge rate" mergePct
            , viewMiniMetric "Issues / Reviews" (String.fromInt m.issuesOpened ++ " / " ++ String.fromInt m.reviewsComments)
            , viewMiniMetric "90d GH / Discord" (String.fromInt m.contributions90d ++ " GH · " ++ String.fromInt m.discordMessages90d ++ " msg (" ++ String.fromInt m.discordActiveDays90d ++ "d)")
            , viewMiniMetric "Aria-reviewed / Coauthored" (String.fromInt m.ariaReviewedPrs ++ " / " ++ String.fromInt m.coauthoredPrs)
            , viewMiniMetric "Earned roles" rolesText
            ]
        , viewContributorPrsSection row.contributorKey maybePrs
        , div [ class "evidence-section-title" ] [ text "Identity evidence" ]
        , viewEvidenceList row.evidence
        ]


viewContributorPrsSection : String -> Maybe ContributorPrsState -> Html Msg
viewContributorPrsSection contributorKey maybePrs =
    case maybePrs of
        Nothing ->
            div []
                [ div [ class "evidence-section-title" ] [ text "Pull Requests" ]
                , div [ class "contributor-sub" ] [ text "Loading pull requests..." ]
                ]

        Just state ->
            div []
                [ div [ class "evidence-section-title" ]
                    [ text
                        (if state.total > 0 then
                            "Pull Requests (" ++ String.fromInt state.total ++ ")"

                         else
                            "Pull Requests"
                        )
                    ]
                , case state.error of
                    Just errText ->
                        div [ class "contributor-sub" ] [ text ("Could not load PRs: " ++ errText) ]

                    Nothing ->
                        if state.loading && List.isEmpty state.items then
                            div [ class "contributor-sub" ] [ text "Loading pull requests..." ]

                        else if List.isEmpty state.items then
                            div [ class "contributor-sub" ] [ text "No recorded pull requests yet." ]

                        else
                            div [ class "contributor-pr-list" ]
                                (List.map viewContributorPrItem state.items
                                    ++ (if state.hasMore then
                                            [ div [ class "contributor-pr-more" ]
                                                [ button
                                                    [ type_ "button"
                                                    , class "btn btn-ghost btn-compact"
                                                    , disabled state.loading
                                                    , onClick (LoadMoreContributorPrs contributorKey)
                                                    ]
                                                    [ text
                                                        (if state.loading then
                                                            "Loading..."

                                                         else
                                                            "Show more"
                                                        )
                                                    ]
                                                ]
                                            ]

                                        else
                                            []
                                       )
                                )
                ]


viewContributorPrItem : ContributorPrItem -> Html Msg
viewContributorPrItem pr =
    let
        dateLabel =
            if not (String.isEmpty pr.mergedAt) then
                "merged " ++ String.left 10 pr.mergedAt

            else if not (String.isEmpty pr.createdAt) then
                "opened " ++ String.left 10 pr.createdAt

            else
                ""

        roleLabel =
            if pr.role == "coauthor" then
                "coauthored"

            else
                "authored"

        stateClass =
            "pr-state-badge pr-state-" ++ pr.state

        roleClass =
            if pr.role == "coauthor" then
                "pr-role-badge pr-role-coauthor"

            else
                "pr-role-badge pr-role-author"
    in
    div [ class "contributor-pr-item" ]
        [ a
            [ href pr.url
            , target "_blank"
            , rel "noopener noreferrer"
            , class "pr-link mono contributor-pr-num"
            ]
            [ text ("#" ++ String.fromInt pr.prNumber) ]
        , span [ class "contributor-pr-title" ] [ text pr.title ]
        , span [ class stateClass ] [ text pr.state ]
        , if String.isEmpty dateLabel then
            text ""

          else
            span [ class "contributor-sub mono" ] [ text dateLabel ]
        , span [ class roleClass ] [ text roleLabel ]
        ]


viewMiniMetric : String -> String -> Html Msg
viewMiniMetric labelText valText =
    div [ class "evidence-metric-item" ]
        [ div [ class "evidence-metric-label" ] [ text labelText ]
        , div [ class "evidence-metric-val mono" ] [ text valText ]
        ]


viewCandidatesTable : Model -> List ContributorCandidate -> Bool -> Html Msg
viewCandidatesTable model candidates available =
    if not available then
        viewTodoEmpty "Candidates appear once the dashboard can reach Aria or the contributor database."

    else if List.isEmpty candidates then
        viewTodoEmpty "No low-confidence identity candidates pending review."

    else
        div [ class "table-wrap" ]
            [ table [ class "data-table" ]
                [ thead []
                    [ tr []
                        [ th [] [ text "Discord" ]
                        , th [] [ text "Candidate GitHub" ]
                        , th [] [ text "Confidence" ]
                        , th [] [ text "Status" ]
                        , th [] [ text "Updated" ]
                        , th [] [ text "Evidence" ]
                        ]
                    ]
                , tbody [] (List.concatMap (viewCandidateRowPair model.expandedContributorKey) candidates)
                ]
            ]


viewCandidateRowPair : Maybe String -> ContributorCandidate -> List (Html Msg)
viewCandidateRowPair expandedKey cand =
    let
        rowKey =
            "cand:" ++ cand.discordUserId ++ ":" ++ String.toLower cand.githubLogin

        isExpanded =
            expandedKey == Just rowKey

        discordLabel =
            if not (String.isEmpty cand.discordDisplayName) then
                cand.discordDisplayName

            else if not (String.isEmpty cand.discordUsername) then
                "@" ++ cand.discordUsername

            else
                "Discord #" ++ cand.discordUserId

        visibleEvidence =
            nonZeroEvidence cand.evidence

        mainRow =
            tr [ class "contributor-row" ]
                [ td []
                    [ div [ class "contributor-primary" ]
                        [ text discordLabel
                        , if cand.discordLeftServer then
                            span [ class "left-server-badge", title "No longer a member of this Discord server" ] [ text "left server" ]

                          else
                            text ""
                        ]
                    , div [ class "contributor-sub mono" ] [ text ("ID " ++ cand.discordUserId) ]
                    ]
                , td []
                    [ if String.isEmpty cand.githubUrl then
                        span [ class "mono" ] [ text ("@" ++ cand.githubLogin) ]

                      else
                        a
                            [ href cand.githubUrl
                            , target "_blank"
                            , rel "noopener noreferrer"
                            , class "pr-link mono"
                            ]
                            [ text ("@" ++ cand.githubLogin) ]
                    ]
                , td [ class "mono" ] [ text (formatConfidencePct cand.score) ]
                , td [] [ span [ class "source-badge source-inferred" ] [ text cand.status ] ]
                , td [ class "mono" ] [ text (String.left 10 cand.updatedAt) ]
                , td []
                    [ button
                        [ type_ "button"
                        , class "btn btn-ghost btn-compact"
                        , onClick (ToggleExpandContributor rowKey)
                        ]
                        [ text
                            (if isExpanded then
                                "Hide"

                             else
                                "Evidence (" ++ String.fromInt (List.length visibleEvidence) ++ ")"
                            )
                        ]
                    ]
                ]
    in
    if isExpanded then
        [ mainRow
        , tr [ class "evidence-detail-row" ]
            [ td [ colspan 6 ]
                [ div [ class "evidence-drawer" ]
                    [ div [ class "evidence-section-title" ] [ text "Identity evidence" ]
                    , viewEvidenceList visibleEvidence
                    ]
                ]
            ]
        ]

    else
        [ mainRow ]


nonZeroEvidence : List ContributorEvidence -> List ContributorEvidence
nonZeroEvidence items =
    List.filter (\e -> abs e.score >= 0.0001) items


hasPositiveEvidence : List ContributorEvidence -> Bool
hasPositiveEvidence items =
    List.foldl
        (\e acc ->
            if e.score > 0 then
                acc + e.score

            else
                acc
        )
        0
        items
        > 0


describeEvidenceFallback : String -> String
describeEvidenceFallback sig =
    case sig of
        "self_handle_claim" ->
            "Stated their GitHub username in a message"

        "github_handle_claim" ->
            "Stated their GitHub username in a message"

        "profile_url_first_person" ->
            "Pasted their own GitHub profile URL"

        "self_claim_profile_url" ->
            "Pasted their own GitHub profile URL"

        "profile_url_bare" ->
            "Pasted a GitHub profile URL"

        "github_profile_url" ->
            "Pasted a GitHub profile URL"

        "litellm_fork_url" ->
            "Linked their fork of BerriAI/litellm"

        "github_fork_url" ->
            "Linked their fork of BerriAI/litellm"

        "pr_authored_first_person" ->
            "Shared a pull request they authored (first-person)"

        "pr_ownership" ->
            "Shared a pull request they authored (first-person)"

        "pr_paste_neutral" ->
            "Linked a pull request authored by this GitHub user"

        "pr_url_author" ->
            "Linked a pull request authored by this GitHub user"

        "pr_link" ->
            "Linked a pull request authored by this GitHub user"

        "issue_opened_first_person" ->
            "Shared a GitHub issue they opened (first-person)"

        "issue_paste_neutral" ->
            "Linked a GitHub issue opened by this GitHub user"

        "issue_url_author" ->
            "Linked a GitHub issue opened by this GitHub user"

        "commit_authored_first_person" ->
            "Shared a commit they authored (first-person)"

        "commit_paste_neutral" ->
            "Linked a commit authored by this GitHub user"

        "gist_url_first_person" ->
            "Shared their own GitHub Gist"

        "back_edge:discord_id_in_profile" ->
            "GitHub profile lists this exact Discord user ID"

        "back_edge:discord_handle_in_profile" ->
            "GitHub profile mentions this Discord handle"

        "back_edge:exact_handle" ->
            "GitHub username matches Discord handle"

        "back_edge:near_handle" ->
            "GitHub username closely matches Discord handle"

        "back_edge:name_similarity" ->
            "GitHub display name matches Discord display name"

        "verified_oauth" ->
            "Verified via GitHub OAuth account link"

        "manual_config_map" ->
            "Configured manually in GITHUB_DISCORD_MAP"

        "manual_override" ->
            "Linked manually by a maintainer"

        "manual" ->
            "Manually verified contributor mapping"

        _ ->
            String.replace "_" " " sig


viewEvidenceList : List ContributorEvidence -> Html Msg
viewEvidenceList items =
    let
        visible =
            nonZeroEvidence items
    in
    if List.isEmpty visible then
        div [ class "contributor-sub" ] [ text "No positive evidence items recorded." ]

    else
        div [ class "evidence-list" ] (List.map viewEvidenceItem visible)


viewEvidenceItem : ContributorEvidence -> Html Msg
viewEvidenceItem item =
    let
        scorePrefix =
            if item.score >= 0 then
                "+"

            else
                ""

        scoreText =
            scorePrefix ++ String.fromInt (round (item.score * 100)) ++ "%"

        scoreClass =
            if item.score < 0 then
                "mono evidence-score evidence-score-neg"

            else
                "mono evidence-score"

        headline =
            if not (String.isEmpty item.description) then
                item.description

            else
                describeEvidenceFallback item.signal

        showEntityUrl =
            not (String.isEmpty item.url) && item.url /= item.messageUrl

        showMessageUrl =
            not (String.isEmpty item.messageUrl)
    in
    div [ class "evidence-item" ]
        [ div [ class "evidence-item-head" ]
            [ span [ class "evidence-description" ] [ text headline ]
            , span [ class scoreClass ] [ text scoreText ]
            , if item.depth > 0 then
                span [ class "contributor-sub mono" ] [ text ("depth " ++ String.fromInt item.depth) ]

              else
                text ""
            , if List.isEmpty item.modifiers then
                text ""

              else
                span [ class "contributor-sub" ] [ text ("[" ++ String.join ", " item.modifiers ++ "]") ]
            ]
        , if showMessageUrl || showEntityUrl then
            div [ class "evidence-links" ]
                [ if showMessageUrl then
                    a
                        [ href item.messageUrl
                        , target "_blank"
                        , rel "noopener noreferrer"
                        , class "pr-link"
                        ]
                        [ text "Source message" ]

                  else
                    text ""
                , if showEntityUrl then
                    a
                        [ href item.url
                        , target "_blank"
                        , rel "noopener noreferrer"
                        , class "pr-link mono"
                        ]
                        [ text item.url ]

                  else
                    text ""
                ]

          else
            text ""
        , if String.isEmpty item.snippet then
            text ""

          else
            div [ class "evidence-snippet" ] [ text item.snippet ]
        , if List.isEmpty item.path then
            text ""

          else
            div [ class "evidence-path mono" ] [ text (String.join " -> " item.path) ]
        ]


formatMappingSource : String -> String
formatMappingSource src =
    case src of
        "verified_oauth" ->
            "verified"

        "github_only" ->
            "github only"

        _ ->
            src


formatRoleLabel : String -> String
formatRoleLabel roleKey =
    case String.toLower (String.trim roleKey) of
        "contributor" ->
            "Contributor"

        "oss_champion" ->
            "OSS Champion"

        "agent_builder" ->
            "Agent Builder"

        "provider_wizard" ->
            "Provider Wizard"

        other ->
            String.replace "_" " " other


viewEarnedRoleBadge : String -> Html Msg
viewEarnedRoleBadge roleKey =
    let
        cleanKey =
            String.toLower (String.trim roleKey)
    in
    span [ class ("role-badge role-" ++ cleanKey) ]
        [ text (formatRoleLabel cleanKey) ]


formatConfidencePct : Float -> String
formatConfidencePct value =
    String.fromInt (round (clamp 0 1 value * 100)) ++ "%"


candidateMatchesSearch : String -> ContributorCandidate -> Bool
candidateMatchesSearch needle cand =
    if String.isEmpty needle then
        True

    else
        let
            haystack =
                String.toLower
                    (String.join " "
                        [ cand.discordDisplayName
                        , cand.discordUsername
                        , cand.discordUserId
                        , cand.githubLogin
                        , cand.status
                        ]
                    )
        in
        String.contains needle haystack


sortCandidates : Bool -> List ContributorCandidate -> List ContributorCandidate
sortCandidates desc cands =
    let
        cmp a b =
            if desc then
                compare b.score a.score

            else
                compare a.score b.score
    in
    List.sortWith cmp cands


viewVerifiedMembers : Model -> Html Msg
viewVerifiedMembers model =
    case model.verifiedMembers of
        VerifiedMembersIdle ->
            div [ class "hero-panel hero-panel-compact" ]
                [ div [ class "hero-header" ]
                    [ h2 [ class "hero-title" ] [ text "Verified Members" ] ]
                , div [ class "loading-state" ] [ text "Loading verified members..." ]
                ]

        VerifiedMembersLoading ->
            div [ class "hero-panel hero-panel-compact" ]
                [ div [ class "hero-header" ]
                    [ h2 [ class "hero-title" ] [ text "Verified Members" ] ]
                , div [ class "loading-state" ] [ text "Loading verified members..." ]
                ]

        VerifiedMembersRestarting state ->
            viewWorkerRestarting "Verified Members" "Discord OAuth2 Verification" state

        VerifiedMembersFailed errMsg ->
            div []
                [ div [ class "banner banner-error" ]
                    [ span [] [ text errMsg ]
                    , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Retry" ]
                    ]
                ]

        VerifiedMembersLoaded payload ->
            viewLoadedVerifiedMembers model payload


viewLoadedVerifiedMembers : Model -> VerifiedMembersPayload -> Html Msg
viewLoadedVerifiedMembers model payload =
    let
        trimmedFilter =
            String.trim model.verifiedMembersFilter

        csvUrl =
            if String.isEmpty trimmedFilter then
                "/api/verified-members.csv"

            else
                "/api/verified-members.csv?q=" ++ encodeQueryKey trimmedFilter

        countMeta =
            if String.isEmpty trimmedFilter then
                String.fromInt payload.total ++ " total"

            else
                String.fromInt payload.filteredTotal ++ " matching · " ++ String.fromInt payload.total ++ " total"
    in
    div []
        [ section [ class "hero-panel hero-panel-compact" ]
            [ div [ class "hero-header" ]
                [ h2 [ class "hero-title" ] [ text "Verified Members" ]
                , div [ class "contributors-card-actions" ]
                    [ div [ class "hero-meta" ]
                        [ span [] [ text "Discord OAuth2 Verification" ]
                        , span [] [ text "·" ]
                        , span [] [ text countMeta ]
                        ]
                    , a
                        [ class "btn btn-primary"
                        , href csvUrl
                        , attribute "download" "verified-members.csv"
                        , title "Download verified members as CSV"
                        ]
                        [ text "Download CSV" ]
                    ]
                ]
            , div [ class "hero-cards hero-cards-4" ]
                [ todoKpi "Verified Members" (String.fromInt payload.summary.total) "Completed Discord OAuth2"
                , todoKpi "Email Verified" (String.fromInt payload.summary.emailVerified) "Confirmed email on Discord"
                , todoKpi "Role Assigned" (String.fromInt payload.summary.roleAssigned) "Granted Verified Discord role"
                , todoKpi "Linked GitHub" (String.fromInt payload.summary.githubLinked) "Matched to a GitHub handle"
                ]
            ]
        , if not payload.available then
            div [ class "banner banner-error" ]
                [ text
                    (if String.isEmpty payload.detail then
                        "Verified members database is not configured."

                     else
                        payload.detail
                    )
                ]

          else
            text ""
        , viewVerificationFunnelSection model
        , section [ class "card" ]
            [ div [ class "contributors-toolbar" ]
                [ div [ class "contributors-filters" ]
                    [ input
                        [ class "filter-input"
                        , type_ "search"
                        , placeholder "Search by Discord user, ID, email, or GitHub login..."
                        , value model.verifiedMembersFilter
                        , onInput VerifiedMembersFilterChanged
                        ]
                        []
                    ]
                , if model.verifiedMembersRefreshing then
                    span [ class "contributors-updating mono" ] [ text "Updating..." ]

                  else
                    span [ class "contributor-sub mono" ] [ text countMeta ]
                ]
            , viewVerifiedMembersTable payload.members payload.available
            ]
        ]


viewVerifiedMembersTable : List VerifiedMemberRow -> Bool -> Html Msg
viewVerifiedMembersTable rows available =
    if List.isEmpty rows then
        div [ class "empty-state" ]
            [ text
                (if available then
                    "No verified members match this search yet."

                 else
                    "Database unavailable."
                )
            ]

    else
        div [ class "table-wrap" ]
            [ table [ class "data-table" ]
                [ thead []
                    [ tr []
                        [ th [] [ text "Discord User" ]
                        , th [] [ text "Email" ]
                        , th [] [ text "Email Status" ]
                        , th [] [ text "Linked GitHub" ]
                        , th [] [ text "Verified" ]
                        , th [] [ text "Role Status" ]
                        ]
                    ]
                , tbody [] (List.map viewVerifiedMemberRow rows)
                ]
            ]


viewVerifiedMemberRow : VerifiedMemberRow -> Html Msg
viewVerifiedMemberRow row =
    let
        primaryName =
            if not (String.isEmpty row.discordGlobalName) then
                row.discordGlobalName

            else if not (String.isEmpty row.discordUsername) then
                "@" ++ row.discordUsername

            else
                row.discordUserId

        secondaryHandle =
            if not (String.isEmpty row.discordGlobalName) && not (String.isEmpty row.discordUsername) then
                "@" ++ row.discordUsername ++ " · " ++ row.discordUserId

            else
                row.discordUserId

        verifiedDateDisplay =
            if String.length row.verifiedAt >= 16 then
                String.replace "T" " " (String.left 16 row.verifiedAt) ++ " UTC"

            else if not (String.isEmpty row.verifiedAt) then
                row.verifiedAt

            else
                "—"
    in
    tr []
        [ td []
            [ div [ class "contributor-name" ] [ text primaryName ]
            , div [ class "contributor-sub mono" ] [ text secondaryHandle ]
            ]
        , td [ class "mono" ] [ text row.email ]
        , td []
            [ if row.emailVerified then
                span [ class "pill pill-ok" ] [ text "Verified" ]

              else
                span [ class "pill pill-warn" ] [ text "Unverified" ]
            ]
        , td []
            [ if not (String.isEmpty row.githubLogin) then
                a
                    [ class "pr-link mono"
                    , href row.githubUrl
                    , target "_blank"
                    , rel "noopener noreferrer"
                    ]
                    [ text ("@" ++ row.githubLogin) ]

              else
                span [ class "contributor-sub" ] [ text "—" ]
            ]
        , td [ class "mono", title row.verifiedAt ] [ text verifiedDateDisplay ]
        , td []
            [ if not (String.isEmpty row.roleAssignedAt) then
                span [ class "pill pill-ok", title ("Assigned at " ++ row.roleAssignedAt) ] [ text "Assigned" ]

              else
                span [ class "pill pill-neutral" ] [ text "Pending" ]
            ]
        ]


viewVerificationFunnelSection : Model -> Html Msg
viewVerificationFunnelSection model =
    let
        rangeMeta =
            case model.verificationMetrics of
                VerificationMetricsLoaded payload ->
                    if not (String.isEmpty payload.startDate) && not (String.isEmpty payload.endDate) then
                        payload.startDate ++ " to " ++ payload.endDate ++ " UTC"

                    else
                        verificationMetricsWindowLabel model.verificationMetricsWindow

                _ ->
                    verificationMetricsWindowLabel model.verificationMetricsWindow
    in
    section [ class "card verify-funnel-card" ]
        [ div [ class "card-header" ]
            [ div []
                [ h3 [ class "card-title" ] [ text "Verification Funnel & Drop-Off" ]
                , div [ class "contributor-sub mono verify-funnel-meta" ] [ text (rangeMeta ++ " · Join cohort (unique tracked members)") ]
                ]
            , div [ class "preset-group" ]
                [ verificationWindowButton model.verificationMetricsWindow VerifyWindow7d "7d"
                , verificationWindowButton model.verificationMetricsWindow VerifyWindow30d "30d"
                , verificationWindowButton model.verificationMetricsWindow VerifyWindowAll "All time"
                ]
            ]
        , viewVerificationFunnelBody model.verificationMetrics
        ]


verificationMetricsWindowLabel : VerificationMetricsWindow -> String
verificationMetricsWindowLabel win =
    case win of
        VerifyWindow7d ->
            "Last 7 days UTC"

        VerifyWindow30d ->
            "Last 30 days UTC"

        VerifyWindowAll ->
            "All time UTC"


verificationWindowButton : VerificationMetricsWindow -> VerificationMetricsWindow -> String -> Html Msg
verificationWindowButton active win labelText =
    button
        [ type_ "button"
        , class
            (if active == win then
                "preset-btn active"

             else
                "preset-btn"
            )
        , onClick (SelectVerificationMetricsWindow win)
        ]
        [ text labelText ]


viewVerificationFunnelBody : VerificationMetricsRemote -> Html Msg
viewVerificationFunnelBody remote =
    case remote of
        VerificationMetricsIdle ->
            div [ class "loading-state" ] [ text "Loading verification funnel metrics..." ]

        VerificationMetricsLoading ->
            div [ class "loading-state" ] [ text "Loading verification funnel metrics..." ]

        VerificationMetricsRestarting state ->
            div [ class "loading-state" ]
                [ text ("Worker restarting — retrying funnel metrics in " ++ String.fromInt state.countdownSeconds ++ "s...") ]

        VerificationMetricsFailed errMsg ->
            div [ class "banner banner-error" ]
                [ span [] [ text ("Could not load verification funnel metrics: " ++ errMsg) ]
                , button [ class "btn btn-ghost", type_ "button", onClick RefreshNow ] [ text "Retry" ]
                ]

        VerificationMetricsLoaded payload ->
            if not payload.available then
                div [ class "banner banner-error" ]
                    [ text
                        (if String.isEmpty payload.detail then
                            "Verification funnel metrics are unavailable."

                         else
                            payload.detail
                        )
                    ]

            else
                let
                    s =
                        payload.summary

                    d =
                        payload.derived

                    joinRateSub =
                        case d.joinToVerifyRate of
                            Just rate ->
                                formatPercent (rate * 100.0) ++ " of join cohort"

                            Nothing ->
                                "No tracked joins in window"

                    clickRateBase =
                        case d.clickToVerifyRate of
                            Just rate ->
                                formatPercent (rate * 100.0) ++ " verified after click"

                            Nothing ->
                                "No cohort clicks in window"

                    clickRateSub =
                        if s.untrackedClicks > 0 then
                            clickRateBase ++ " · " ++ formatInt s.untrackedClicks ++ " inferred"

                        else
                            clickRateBase

                    bounceRateSub =
                        case d.bounceRate of
                            Just rate ->
                                formatPercent (rate * 100.0) ++ " bounce rate"

                            Nothing ->
                                "No tracked joins in window"

                    errorLabel =
                        (if s.verifyError == 1 then
                            "1 OAuth error"

                         else
                            formatInt s.verifyError ++ " OAuth errors"
                        )
                            ++ " · all sessions"
                in
                div []
                    [ if not payload.membersIntent then
                        div [ class "banner banner-warn verify-funnel-notice" ]
                            [ text "Server Members Intent is not enabled on the bot worker yet — joins, leaves before verifying, and bounce rate require DISCORD_MEMBERS_INTENT=true." ]

                      else
                        text ""
                    , viewVerificationCohortContextNote s
                    , div [ class "hero-cards verify-funnel-cards" ]
                        [ verifyFunnelKpi "Joined (Cohort)" (formatInt s.joined) (formatInt s.stillUnverified ++ " still unverified") ""
                        , verifyFunnelKpi "Clicked Verify (Cohort)" (formatInt s.verifyStarted) clickRateSub ""
                        , verifyFunnelKpi "Verified (Cohort)" (formatInt s.verified) joinRateSub "verify-kpi-positive"
                        , verifyFunnelKpi
                            "Left Before Verifying"
                            (formatInt s.leftBeforeVerifying)
                            bounceRateSub
                            (if s.leftBeforeVerifying > 0 then
                                "verify-kpi-dropoff"

                             else
                                ""
                            )
                        , verifyFunnelKpi "OAuth Declined" (formatInt s.verifyDenied) errorLabel ""
                        , verifyFunnelKpi "Median Time to Verify" (formatMedianDuration d.medianTimeToVerifySeconds) "Join to verified (cohort)" "verify-kpi-duration"
                        ]
                    , viewVerificationFunnelTable payload.byDay
                    ]


viewVerificationCohortContextNote : VerificationFunnelSummary -> Html Msg
viewVerificationCohortContextNote s =
    let
        outsideNote =
            if s.verifiedOutsideCohort <= 0 then
                Nothing

            else if s.verifiedBeforeTracking > 0 && s.verifiedFromEarlierCohort == 0 then
                Just
                    ("Also verified: "
                        ++ formatInt s.verifiedBeforeTracking
                        ++ (if s.verifiedBeforeTracking == 1 then
                                " member who joined before tracking started"

                            else
                                " members who joined before tracking started"
                           )
                        ++ " (excluded from cohort rates)."
                    )

            else if s.verifiedBeforeTracking == 0 && s.verifiedFromEarlierCohort > 0 then
                Just
                    ("Also verified in window: "
                        ++ formatInt s.verifiedFromEarlierCohort
                        ++ (if s.verifiedFromEarlierCohort == 1 then
                                " member who joined before this window"

                            else
                                " members who joined before this window"
                           )
                        ++ " (excluded from cohort rates)."
                    )

            else
                Just
                    ("Also verified in window: "
                        ++ formatInt s.verifiedOutsideCohort
                        ++ " members outside this join cohort ("
                        ++ formatInt s.verifiedBeforeTracking
                        ++ " joined before tracking started, "
                        ++ formatInt s.verifiedFromEarlierCohort
                        ++ " joined before this window) — excluded from cohort rates."
                    )

        unattributedNote =
            if s.unattributedClicks <= 0 then
                Nothing

            else
                Just
                    (formatInt s.unattributedClicks
                        ++ (if s.unattributedClicks == 1 then
                                " additional unattributed verify click outside this cohort."

                            else
                                " additional unattributed verify clicks outside this cohort."
                           )
                    )

        notes =
            List.filterMap identity [ outsideNote, unattributedNote ]
    in
    if List.isEmpty notes then
        text ""

    else
        div [ class "verify-funnel-cohort-note" ]
            [ text (String.join " " notes) ]


verifyFunnelKpi : String -> String -> String -> String -> Html Msg
verifyFunnelKpi labelText valueText subText extraClass =
    div [ class "kpi-card kpi-card-compact verify-funnel-kpi" ]
        [ div [ class "kpi-label" ] [ text labelText ]
        , div
            [ class
                (if String.isEmpty extraClass then
                    "kpi-value verify-funnel-value"

                 else
                    "kpi-value verify-funnel-value " ++ extraClass
                )
            ]
            [ text valueText ]
        , p [ class "kpi-sub" ] [ text subText ]
        ]


viewVerificationFunnelTable : List VerificationFunnelDay -> Html Msg
viewVerificationFunnelTable rows =
    if List.isEmpty rows then
        div [ class "empty-state" ] [ text "No verification funnel activity recorded in this window yet." ]

    else
        div [ class "table-wrap verify-funnel-table-wrap" ]
            [ table [ class "data-table" ]
                [ thead []
                    [ tr []
                        [ th [] [ text "Join Date (UTC)" ]
                        , th [] [ text "Joined" ]
                        , th [] [ text "Clicked Verify" ]
                        , th [] [ text "Verified" ]
                        , th [] [ text "Left Unverified" ]
                        , th [] [ text "Still Unverified" ]
                        , th [] [ text "Declined" ]
                        , th [] [ text "Verify Rate" ]
                        , th [] [ text "Bounce Rate" ]
                        ]
                    ]
                , tbody [] (List.map viewVerificationFunnelDayRow rows)
                ]
            ]


viewVerificationFunnelDayRow : VerificationFunnelDay -> Html Msg
viewVerificationFunnelDayRow day =
    tr []
        [ td [ class "mono" ] [ text day.date ]
        , td [ class "mono" ] [ text (formatInt day.joined) ]
        , td [ class "mono" ] [ text (formatInt day.verifyStarted) ]
        , td
            [ class
                (if day.verified > 0 then
                    "mono insights-join-text"

                 else
                    "mono"
                )
            ]
            [ text (formatInt day.verified) ]
        , td
            [ class
                (if day.leftBeforeVerifying > 0 then
                    "mono insights-leave-text"

                 else
                    "mono"
                )
            ]
            [ text (formatInt day.leftBeforeVerifying) ]
        , td [ class "mono" ] [ text (formatInt day.stillUnverified) ]
        , td [ class "mono" ] [ text (formatInt day.verifyDenied) ]
        , td [ class "mono" ] [ text (formatDayRatio day.verified day.joined) ]
        , td [ class "mono" ] [ text (formatDayRatio day.leftBeforeVerifying day.joined) ]
        ]


formatDayRatio : Int -> Int -> String
formatDayRatio numerator denominator =
    if denominator <= 0 then
        "—"

    else
        formatPercent ((toFloat numerator / toFloat denominator) * 100.0)


formatMedianDuration : Maybe Float -> String
formatMedianDuration maybeSeconds =
    case maybeSeconds of
        Nothing ->
            "—"

        Just rawSecs ->
            let
                totalSecs =
                    max 0 (round rawSecs)
            in
            if totalSecs < 60 then
                String.fromInt totalSecs ++ "s"

            else if totalSecs < 3600 then
                let
                    mins =
                        totalSecs // 60

                    remSecs =
                        modBy 60 totalSecs
                in
                if remSecs == 0 then
                    String.fromInt mins ++ "m"

                else
                    String.fromInt mins ++ "m " ++ String.fromInt remSecs ++ "s"

            else if totalSecs < 86400 then
                let
                    hours =
                        totalSecs // 3600

                    remMins =
                        modBy 3600 totalSecs // 60
                in
                if remMins == 0 then
                    String.fromInt hours ++ "h"

                else
                    String.fromInt hours ++ "h " ++ String.fromInt remMins ++ "m"

            else
                let
                    days =
                        totalSecs // 86400

                    remHours =
                        modBy 86400 totalSecs // 3600
                in
                if remHours == 0 then
                    String.fromInt days ++ "d"

                else
                    String.fromInt days ++ "d " ++ String.fromInt remHours ++ "h"


monthStart : String -> String
monthStart isoDate =
    if String.length isoDate >= 7 then
        String.left 7 isoDate ++ "-01"

    else
        isoDate


subtractDays : Int -> String -> String
subtractDays count isoDate =
    case parseIsoDate isoDate of
        Just ( y, m, d ) ->
            let
                ( ny, nm, nd ) =
                    stepBackDays count y m d
            in
            String.padLeft 4 '0' (String.fromInt ny)
                ++ "-"
                ++ String.padLeft 2 '0' (String.fromInt nm)
                ++ "-"
                ++ String.padLeft 2 '0' (String.fromInt nd)

        Nothing ->
            isoDate


parseIsoDate : String -> Maybe ( Int, Int, Int )
parseIsoDate text =
    case String.split "-" (String.left 10 text) of
        [ ys, ms, ds ] ->
            Maybe.map3 (\y m d -> ( y, m, d ))
                (String.toInt ys)
                (String.toInt ms)
                (String.toInt ds)

        _ ->
            Nothing


stepBackDays : Int -> Int -> Int -> Int -> ( Int, Int, Int )
stepBackDays remaining y m d =
    if remaining <= 0 then
        ( y, m, d )

    else if d > 1 then
        stepBackDays (remaining - 1) y m (d - 1)

    else if m > 1 then
        let
            prevM =
                m - 1
        in
        stepBackDays (remaining - 1) y prevM (daysInMonth y prevM)

    else
        let
            prevY =
                y - 1
        in
        stepBackDays (remaining - 1) prevY 12 31


daysInMonth : Int -> Int -> Int
daysInMonth year month =
    case month of
        2 ->
            if isLeapYear year then
                29

            else
                28

        4 ->
            30

        6 ->
            30

        9 ->
            30

        11 ->
            30

        _ ->
            31


isLeapYear : Int -> Bool
isLeapYear year =
    (modBy 4 year == 0 && modBy 100 year /= 0) || modBy 400 year == 0
