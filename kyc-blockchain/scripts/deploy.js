const { ethers, artifacts } = require("hardhat");
const fs   = require("fs");
const path = require("path");

async function main() {
  const [deployer] = await ethers.getSigners();

  console.log("\n╔══════════════════════════════════════════════╗");
  console.log("║   TrustGate — Smart Contract Deployment      ║");
  console.log("╚══════════════════════════════════════════════╝\n");
  console.log("Deployer address :", deployer.address);
  console.log("Deployer balance :", ethers.formatEther(await ethers.provider.getBalance(deployer.address)), "ETH\n");

  // ── Deploy ──────────────────────────────────────────────────────────────────
  const Factory  = await ethers.getContractFactory("TrustGateLedger");
  const contract = await Factory.deploy();
  await contract.waitForDeployment();

  const address = await contract.getAddress();
  const deployTx = contract.deploymentTransaction();
  const receipt  = await deployTx.wait();

  console.log("✅  TrustGateLedger deployed!");
  console.log("    Contract address :", address);
  console.log("    Deploy tx hash   :", receipt.hash);
  console.log("    Block number     :", receipt.blockNumber);
  console.log("    Gas used         :", receipt.gasUsed.toString());

  // ── Write contract-config.json for gateway ──────────────────────────────────
  const artifact = await artifacts.readArtifact("TrustGateLedger");

  const config = {
    address,
    abi: artifact.abi,
    network: "Hardhat Local Testnet (chainId 31337)",
    deployedAt: new Date().toISOString(),
    deployTxHash: receipt.hash,
    deployBlockNumber: receipt.blockNumber
  };

  const outputPath = path.join(__dirname, "../../kyc-gateway/src/contract-config.json");
  fs.writeFileSync(outputPath, JSON.stringify(config, null, 2));

  console.log("\n📄  contract-config.json written to:");
  console.log("    ", outputPath);
  console.log("\n🚀  Gateway is now ready to submit real on-chain transactions.\n");
}

main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
