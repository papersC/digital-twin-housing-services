// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title HousingTwinProvenance
 * @notice Permissioned consortium smart contract for immutable anchoring of
 *         public housing digital twin state snapshots, AI/agent model versions,
 *         counterfactual policy simulations, and k-of-n inter-agency approvals.
 * @dev Designed for permissioned EVM networks (e.g., Hyperledger Besu IBFT 2.0).
 */
contract HousingTwinProvenance {
    enum AgencyRole {
        NONE,
        HOUSING_AUTHORITY,
        FINANCE_MINISTRY,
        LAND_REGISTRY,
        AUDIT_OFFICE
    }

    struct StateAnchor {
        uint256 epochId;
        bytes32 stateMerkleRoot;
        bytes32 sentimentDigest;
        bytes32 modelVersionHash;
        bytes32 policySimHash;
        bytes32 prevAnchorHash;
        uint256 timestamp;
        address submittedBy;
    }

    struct ModelVersionRecord {
        bytes32 modelHash;
        string semanticVersion;
        string artifactUri;
        uint256 registeredAt;
        bool active;
    }

    struct GovernanceProposal {
        uint256 proposalId;
        bytes32 policyActionHash;
        bytes32 simulationProofHash;
        uint8 approvalCount;
        bool executed;
        uint256 createdAt;
        mapping(address => bool) approvedBy;
    }

    address public admin;
    address public twinOrchestrator;
    uint8 public immutable approvalQuorum;

    mapping(address => AgencyRole) public agencyRoles;
    mapping(uint256 => StateAnchor) public stateAnchors;
    mapping(bytes32 => ModelVersionRecord) public modelRegistry;
    mapping(uint256 => GovernanceProposal) private proposals;

    uint256 public latestEpochId;
    uint256 public proposalCount;
    bytes32 public latestAnchorHash;

    event StateAnchored(
        uint256 indexed epochId,
        bytes32 indexed stateMerkleRoot,
        bytes32 modelVersionHash,
        bytes32 sentimentDigest,
        uint256 timestamp
    );
    event ModelRegistered(bytes32 indexed modelHash, string semanticVersion, uint256 timestamp);
    event ProposalCreated(uint256 indexed proposalId, bytes32 policyActionHash, bytes32 simulationProofHash);
    event ProposalApproved(uint256 indexed proposalId, address indexed agency, uint8 approvalCount);
    event ProposalExecuted(uint256 indexed proposalId, bytes32 policyActionHash, uint256 timestamp);

    modifier onlyAdmin() {
        require(msg.sender == admin, "Only consortium admin");
        _;
    }

    modifier onlyOrchestrator() {
        require(msg.sender == twinOrchestrator, "Only authorized twin orchestrator");
        _;
    }

    modifier onlyConsortiumAgency() {
        require(agencyRoles[msg.sender] != AgencyRole.NONE, "Unauthorized agency");
        _;
    }

    constructor(address _twinOrchestrator, uint8 _approvalQuorum) {
        require(_twinOrchestrator != address(0), "Invalid orchestrator");
        require(_approvalQuorum >= 2, "Quorum must be at least 2");
        admin = msg.sender;
        twinOrchestrator = _twinOrchestrator;
        approvalQuorum = _approvalQuorum;
        latestAnchorHash = bytes32(0);
    }

    function assignAgencyRole(address agency, AgencyRole role) external onlyAdmin {
        require(agency != address(0), "Invalid agency address");
        agencyRoles[agency] = role;
    }

    function registerModelVersion(
        bytes32 modelHash,
        string calldata semanticVersion,
        string calldata artifactUri
    ) external onlyConsortiumAgency {
        require(modelHash != bytes32(0), "Invalid model hash");
        require(!modelRegistry[modelHash].active, "Model already registered");
        modelRegistry[modelHash] = ModelVersionRecord({
            modelHash: modelHash,
            semanticVersion: semanticVersion,
            artifactUri: artifactUri,
            registeredAt: block.timestamp,
            active: true
        });
        emit ModelRegistered(modelHash, semanticVersion, block.timestamp);
    }

    /**
     * @notice Anchor a Merkle-batched digital twin state snapshot and sentiment digest on-chain.
     */
    function anchorTwinState(
        bytes32 stateMerkleRoot,
        bytes32 sentimentDigest,
        bytes32 modelVersionHash,
        bytes32 policySimHash
    ) external onlyOrchestrator returns (uint256 epochId) {
        require(modelRegistry[modelVersionHash].active, "Unregistered AI model version");
        epochId = ++latestEpochId;
        stateAnchors[epochId] = StateAnchor({
            epochId: epochId,
            stateMerkleRoot: stateMerkleRoot,
            sentimentDigest: sentimentDigest,
            modelVersionHash: modelVersionHash,
            policySimHash: policySimHash,
            prevAnchorHash: latestAnchorHash,
            timestamp: block.timestamp,
            submittedBy: msg.sender
        });
        latestAnchorHash = keccak256(
            abi.encodePacked(epochId, stateMerkleRoot, sentimentDigest, modelVersionHash, latestAnchorHash)
        );
        emit StateAnchored(epochId, stateMerkleRoot, modelVersionHash, sentimentDigest, block.timestamp);
    }

    /**
     * @notice Propose an inter-agency policy change or crisis triage action backed by a simulation proof.
     */
    function proposePolicyAction(
        bytes32 policyActionHash,
        bytes32 simulationProofHash
    ) external onlyConsortiumAgency returns (uint256 proposalId) {
        proposalId = ++proposalCount;
        GovernanceProposal storage p = proposals[proposalId];
        p.proposalId = proposalId;
        p.policyActionHash = policyActionHash;
        p.simulationProofHash = simulationProofHash;
        p.approvalCount = 1;
        p.executed = false;
        p.createdAt = block.timestamp;
        p.approvedBy[msg.sender] = true;
        emit ProposalCreated(proposalId, policyActionHash, simulationProofHash);
        emit ProposalApproved(proposalId, msg.sender, 1);
    }

    /**
     * @notice Endorse a pending policy proposal; automatically marks executed once k-of-n quorum is met.
     */
    function approvePolicyAction(uint256 proposalId) external onlyConsortiumAgency {
        GovernanceProposal storage p = proposals[proposalId];
        require(p.proposalId != 0, "Proposal does not exist");
        require(!p.executed, "Proposal already executed");
        require(!p.approvedBy[msg.sender], "Agency already approved");

        p.approvedBy[msg.sender] = true;
        p.approvalCount += 1;
        emit ProposalApproved(proposalId, msg.sender, p.approvalCount);

        if (p.approvalCount >= approvalQuorum) {
            p.executed = true;
            emit ProposalExecuted(proposalId, p.policyActionHash, block.timestamp);
        }
    }

    /**
     * @notice Verify whether a supplied off-chain state Merkle root matches the immutable on-chain anchor.
     */
    function verifyStateIntegrity(uint256 epochId, bytes32 candidateMerkleRoot) external view returns (bool) {
        return stateAnchors[epochId].stateMerkleRoot == candidateMerkleRoot;
    }
}
