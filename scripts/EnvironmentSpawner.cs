using Godot;
using System;
using System.Collections.Generic;

/// <summary>
/// Detailed Environment Generator - Creates realistic buildings, trees, and props
/// Features: Varied architecture, detailed vegetation, street furniture
/// PERFORMANCE OPTIMIZED: 
/// - Reduced mesh complexity (lower poly counts)
/// - Disabled shadows on small objects
/// - Reduced omni light count and disabled their shadows
/// - Optimized window rendering (front facades only)
/// - Configurable spawn density for scalability
/// </summary>
public partial class EnvironmentSpawner : Node3D
{
    [ExportGroup("Spawn Settings")]
    [Export] public bool SpawnBuildings = true;
    [Export] public bool SpawnTrees = true;
    [Export] public bool SpawnStreetFurniture = true;
    [Export] public bool SpawnVehicles = true;

    [ExportGroup("Density")]
    [Export] public int BuildingClusters = 4;
    // Reduced default tree density for better performance; increase if needed
    [Export] public int TreesPerArea = 12;
    // Fewer street lights by default to reduce light count
    [Export] public int StreetLightsCount = 8;

    // Materials
    private StandardMaterial3D _brickMat;
    private StandardMaterial3D _concreteMat;
    private StandardMaterial3D _glassMat;
    private StandardMaterial3D _roofMat;
    private StandardMaterial3D _trunkMat;
    private StandardMaterial3D _leavesMat;
    private StandardMaterial3D _asphaltMat;

    private RandomNumberGenerator _rng = new RandomNumberGenerator();

    public override void _Ready()
    {
        _rng.Randomize();
        // Ensure no street furniture (poles, lamps, trashcans) are spawned at runtime
        SpawnStreetFurniture = false;
        StreetLightsCount = 0;
        InitializeMaterials();
        PopulateEnvironment();
    }

    private void InitializeMaterials()
    {
        // Brick material for buildings
        _brickMat = new StandardMaterial3D();
        _brickMat.AlbedoColor = new Color(0.65f, 0.4f, 0.35f);
        _brickMat.Roughness = 0.85f;
        _brickMat.Metallic = 0f;

        // Concrete material
        _concreteMat = new StandardMaterial3D();
        _concreteMat.AlbedoColor = new Color(0.75f, 0.73f, 0.7f);
        _concreteMat.Roughness = 0.9f;

        // Glass material
        _glassMat = new StandardMaterial3D();
        _glassMat.AlbedoColor = new Color(0.4f, 0.5f, 0.6f, 0.4f);
        _glassMat.Transparency = BaseMaterial3D.TransparencyEnum.Alpha;
        _glassMat.Metallic = 0.8f;
        _glassMat.Roughness = 0.05f;

        // Roof material
        _roofMat = new StandardMaterial3D();
        _roofMat.AlbedoColor = new Color(0.3f, 0.25f, 0.2f);
        _roofMat.Roughness = 0.7f;

        // Tree trunk - Enhanced bark texture
        _trunkMat = new StandardMaterial3D();
        _trunkMat.AlbedoColor = new Color(0.32f, 0.22f, 0.13f);
        _trunkMat.Roughness = 0.95f;
        _trunkMat.NormalEnabled = true;
        _trunkMat.NormalScale = 1.2f;
        _trunkMat.Uv1Scale = new Vector3(2, 4, 2);

        // Leaves - Enhanced for realism
        _leavesMat = new StandardMaterial3D();
        _leavesMat.AlbedoColor = new Color(0.18f, 0.48f, 0.12f);
        _leavesMat.Roughness = 0.75f;
        _leavesMat.Metallic = 0.0f;
        // Add subsurface scattering for leaf translucency
        _leavesMat.SubsurfScatterEnabled = true;
        _leavesMat.SubsurfScatterStrength = 0.15f;
        _leavesMat.SubsurfScatterSkinMode = false;
        // Add slight normal mapping effect for leaf surface detail
        _leavesMat.NormalEnabled = true;
        _leavesMat.NormalScale = 0.5f;
        // UV detail for texture-like appearance
        _leavesMat.Uv1Scale = new Vector3(3, 3, 3);

        // Removed metal pole material to eliminate metal poles from the environment

        // Asphalt
        _asphaltMat = new StandardMaterial3D();
        _asphaltMat.AlbedoColor = new Color(0.2f, 0.2f, 0.2f);
        _asphaltMat.Roughness = 0.95f;
    }

    private void PopulateEnvironment()
    {
        GD.Print("\n🏗️ Populating environment...");

        // Only spawn residential buildings, trees, and parks/grass.
        // This removes street furniture, vehicles, and other props.
        if (SpawnBuildings)
        {
            // Create residential building clusters only
            CreateBuildingCluster(new Vector3(35, 0, 35), 4, "Residential");
            CreateBuildingCluster(new Vector3(-40, 0, 40), 3, "Residential");
            CreateBuildingCluster(new Vector3(50, 0, -35), 5, "Residential");
            CreateBuildingCluster(new Vector3(-35, 0, -45), 3, "Residential");
            CreateBuildingCluster(new Vector3(0, 0, 60), 2, "Residential");
            CreateBuildingCluster(new Vector3(-60, 0, 0), 3, "Residential");
        }

        if (SpawnTrees)
        {
            // Tree lines along roads (use configurable density)
            CreateTreeLine(new Vector3(12, 0, -80), TreesPerArea, new Vector3(0, 0, 8));
            CreateTreeLine(new Vector3(-12, 0, -80), TreesPerArea, new Vector3(0, 0, 8));
            CreateTreeLine(new Vector3(-80, 0, 12), TreesPerArea, new Vector3(8, 0, 0));

            // Random tree clusters (parks) - scaled by density
            CreatePark(new Vector3(60, 0, 60), 15f, Mathf.Clamp(TreesPerArea / 2, 4, TreesPerArea));
            CreatePark(new Vector3(-55, 0, -55), 12f, Mathf.Clamp(TreesPerArea / 3, 3, TreesPerArea));
        }

        GD.Print("✓ Environment population complete");
    }

    private void CreateBuildingCluster(Vector3 center, int count, string style)
    {
        for (int i = 0; i < count; i++)
        {
            Vector3 offset = new Vector3(
                _rng.RandfRange(-18, 18),
                0,
                _rng.RandfRange(-18, 18)
            );
            Vector3 pos = center + offset;

            // Vary building style based on cluster type
            switch (style)
            {
                case "Residential":
                    CreateResidentialBuilding(pos);
                    break;
                case "Commercial":
                    CreateCommercialBuilding(pos);
                    break;
                case "Industrial":
                    CreateIndustrialBuilding(pos);
                    break;
                default:
                    if (_rng.Randf() > 0.5f)
                        CreateResidentialBuilding(pos);
                    else
                        CreateCommercialBuilding(pos);
                    break;
            }
        }
    }

    private void CreateResidentialBuilding(Vector3 pos)
    {
        var building = new StaticBody3D();
        building.Name = "ResidentialBuilding";

        float width = _rng.RandfRange(8, 14);
        float depth = _rng.RandfRange(8, 12);
        float height = _rng.RandfRange(8, 16);

        // Main structure
        var mainBody = CreateBuildingBody(new Vector3(width, height, depth), _brickMat);
        mainBody.Position = new Vector3(0, height / 2, 0);
        building.AddChild(mainBody);

        // Roof (pitched)
        var roof = CreatePitchedRoof(width + 0.5f, depth + 0.5f, 2f);
        roof.Position = new Vector3(0, height + 1f, 0);
        building.AddChild(roof);

        // Windows
        CreateWindowGrid(building, new Vector3(width, height, depth), 3, (int)(height / 3));

        // Door
        CreateDoor(building, new Vector3(0, 1.2f, depth / 2 + 0.01f));

        // Chimney (sometimes)
        if (_rng.Randf() > 0.5f)
        {
            var chimney = new MeshInstance3D();
            var chimneyMesh = new BoxMesh();
            chimneyMesh.Size = new Vector3(0.6f, 2f, 0.6f);
            chimney.Mesh = chimneyMesh;
            chimney.MaterialOverride = _brickMat;
            chimney.Position = new Vector3(width / 3, height + 2f, 0);
            building.AddChild(chimney);
        }

        // Collision
        AddBuildingCollision(building, new Vector3(width, height, depth));

        building.Position = pos;
        AddChild(building);
    }

    private void CreateCommercialBuilding(Vector3 pos)
    {
        var building = new StaticBody3D();
        building.Name = "CommercialBuilding";

        float width = _rng.RandfRange(12, 20);
        float depth = _rng.RandfRange(10, 18);
        float height = _rng.RandfRange(15, 30);

        // Main structure (more modern look)
        var mainBody = CreateBuildingBody(new Vector3(width, height, depth), _concreteMat);
        mainBody.Position = new Vector3(0, height / 2, 0);
        building.AddChild(mainBody);

        // Flat roof with parapet
        var parapet = new MeshInstance3D();
        var parapetMesh = new BoxMesh();
        parapetMesh.Size = new Vector3(width + 0.4f, 1f, depth + 0.4f);
        parapet.Mesh = parapetMesh;
        parapet.MaterialOverride = _concreteMat;
        parapet.Position = new Vector3(0, height + 0.5f, 0);
        building.AddChild(parapet);

        // Large glass windows
        CreateGlassFacade(building, new Vector3(width, height, depth));

        // Entrance overhang
        var overhang = new MeshInstance3D();
        var overhangMesh = new BoxMesh();
        overhangMesh.Size = new Vector3(4, 0.3f, 2);
        overhang.Mesh = overhangMesh;
        overhang.MaterialOverride = _concreteMat;
        overhang.Position = new Vector3(0, 3.5f, depth / 2 + 1);
        building.AddChild(overhang);

        // AC units on roof
        for (int i = 0; i < 2; i++)
        {
            var ac = new MeshInstance3D();
            var acMesh = new BoxMesh();
            acMesh.Size = new Vector3(2, 1.5f, 2);
            ac.Mesh = acMesh;
            ac.MaterialOverride = _concreteMat;
            ac.Position = new Vector3((i - 0.5f) * 4, height + 1.5f, 0);
            building.AddChild(ac);
        }

        AddBuildingCollision(building, new Vector3(width, height, depth));
        building.Position = pos;
        AddChild(building);
    }

    private void CreateIndustrialBuilding(Vector3 pos)
    {
        var building = new StaticBody3D();
        building.Name = "IndustrialBuilding";

        float width = _rng.RandfRange(15, 25);
        float depth = _rng.RandfRange(20, 35);
        float height = _rng.RandfRange(8, 14);

        // Warehouse-style body
        var mainBody = CreateBuildingBody(new Vector3(width, height, depth), _concreteMat);
        mainBody.Position = new Vector3(0, height / 2, 0);
        building.AddChild(mainBody);

        // Corrugated roof (slightly angled)
        var roofMesh = new MeshInstance3D();
        var roof = new BoxMesh();
        roof.Size = new Vector3(width + 1, 0.5f, depth + 1);
        roofMesh.Mesh = roof;
        roofMesh.MaterialOverride = _concreteMat;
        roofMesh.Position = new Vector3(0, height + 0.25f, 0);
        roofMesh.RotationDegrees = new Vector3(3, 0, 0);
        building.AddChild(roofMesh);

        // Large loading doors
        for (int i = 0; i < 2; i++)
        {
            var door = new MeshInstance3D();
            var doorMesh = new BoxMesh();
            doorMesh.Size = new Vector3(4, 5, 0.2f);
            door.Mesh = doorMesh;
            var doorMat = new StandardMaterial3D();
            doorMat.AlbedoColor = new Color(0.3f, 0.35f, 0.4f);
            doorMat.Metallic = 0.6f;
            door.MaterialOverride = doorMat;
            door.Position = new Vector3((i - 0.5f) * 6, 2.5f, depth / 2 + 0.11f);
            building.AddChild(door);
        }

        AddBuildingCollision(building, new Vector3(width, height, depth));
        building.Position = pos;
        AddChild(building);
    }

    private MeshInstance3D CreateBuildingBody(Vector3 size, StandardMaterial3D material)
    {
        var mesh = new MeshInstance3D();
        var box = new BoxMesh();
        box.Size = size;
        mesh.Mesh = box;
        mesh.MaterialOverride = material;
        // Performance: Enable visibility range for LOD
        mesh.VisibilityRangeBegin = 0;
        mesh.VisibilityRangeEnd = 150; // Fade out distant buildings
        mesh.VisibilityRangeFadeMode = GeometryInstance3D.VisibilityRangeFadeModeEnum.Self;
        mesh.CastShadow = GeometryInstance3D.ShadowCastingSetting.On;
        return mesh;
    }

    private MeshInstance3D CreatePitchedRoof(float width, float depth, float height)
    {
        var roof = new MeshInstance3D();
        var prism = new PrismMesh();
        prism.Size = new Vector3(width, height, depth);
        roof.Mesh = prism;
        roof.MaterialOverride = _roofMat;
        roof.RotationDegrees = new Vector3(0, 90, 0);
        return roof;
    }

    private void CreateWindowGrid(StaticBody3D building, Vector3 buildingSize, int cols, int rows)
    {
        float windowWidth = 1.2f;
        float windowHeight = 1.5f;
        float spacingX = buildingSize.X / (cols + 1);
        float spacingY = buildingSize.Y / (rows + 1);

        // PERFORMANCE: Only render front facade windows to reduce draw calls
        // Front facade only
        float zOffset = buildingSize.Z / 2 + 0.02f;
        for (int x = 1; x <= cols; x++)
        {
            for (int y = 1; y <= rows; y++)
            {
                var window = new MeshInstance3D();
                var windowMesh = new BoxMesh();
                windowMesh.Size = new Vector3(windowWidth, windowHeight, 0.05f);
                window.Mesh = windowMesh;
                window.MaterialOverride = _glassMat;
                window.Position = new Vector3(
                    (x - (cols + 1) / 2f) * spacingX,
                    y * spacingY,
                    zOffset
                );
                window.CastShadow = GeometryInstance3D.ShadowCastingSetting.Off;
                building.AddChild(window);
            }
        }
    }

    private void CreateGlassFacade(StaticBody3D building, Vector3 buildingSize)
    {
        // Large glass panels for commercial buildings
        var frontGlass = new MeshInstance3D();
        var glassMesh = new BoxMesh();
        glassMesh.Size = new Vector3(buildingSize.X * 0.8f, buildingSize.Y * 0.7f, 0.1f);
        frontGlass.Mesh = glassMesh;
        frontGlass.MaterialOverride = _glassMat;
        frontGlass.Position = new Vector3(0, buildingSize.Y * 0.45f, buildingSize.Z / 2 + 0.06f);
        building.AddChild(frontGlass);
    }

    private void CreateDoor(StaticBody3D building, Vector3 position)
    {
        var door = new MeshInstance3D();
        var doorMesh = new BoxMesh();
        doorMesh.Size = new Vector3(1.2f, 2.4f, 0.1f);
        door.Mesh = doorMesh;
        var doorMat = new StandardMaterial3D();
        doorMat.AlbedoColor = new Color(0.3f, 0.2f, 0.15f);
        doorMat.Roughness = 0.7f;
        door.MaterialOverride = doorMat;
        door.Position = position;
        building.AddChild(door);
    }

    private void AddBuildingCollision(StaticBody3D building, Vector3 size)
    {
        var collision = new CollisionShape3D();
        var shape = new BoxShape3D();
        shape.Size = size;
        collision.Shape = shape;
        collision.Position = new Vector3(0, size.Y / 2, 0);
        building.AddChild(collision);
    }

    private void CreateTreeLine(Vector3 start, int count, Vector3 spacing)
    {
        for (int i = 0; i < count; i++)
        {
            Vector3 pos = start + spacing * i;
            // Add slight random offset
            pos += new Vector3(_rng.RandfRange(-1, 1), 0, _rng.RandfRange(-1, 1));
            CreateDetailedTree(pos);
        }
    }

    private void CreatePark(Vector3 center, float radius, int treeCount)
    {
        for (int i = 0; i < treeCount; i++)
        {
            float angle = _rng.RandfRange(0, Mathf.Tau);
            float dist = _rng.RandfRange(0, radius);
            Vector3 pos = center + new Vector3(Mathf.Cos(angle) * dist, 0, Mathf.Sin(angle) * dist);
            CreateDetailedTree(pos);
        }

        // Add grass patch - Enhanced realistic ground
        var grass = new MeshInstance3D();
        var grassMesh = new CylinderMesh();
        grassMesh.TopRadius = radius;
        grassMesh.BottomRadius = radius;
        grassMesh.Height = 0.1f;
        grass.Mesh = grassMesh;
        var grassMat = new StandardMaterial3D();
        grassMat.AlbedoColor = new Color(0.22f, 0.52f, 0.18f);
        grassMat.Roughness = 0.95f;
        // Add depth and texture to grass
        grassMat.NormalEnabled = true;
        grassMat.NormalScale = 0.8f;
        grassMat.Uv1Scale = new Vector3(radius * 2, radius * 2, 1);
        grass.MaterialOverride = grassMat;
        grass.Position = center + Vector3.Up * 0.05f;
        AddChild(grass);
    }

    private void CreateDetailedTree(Vector3 pos)
    {
        var tree = new StaticBody3D();
        tree.Name = "Tree";

        float trunkHeight = _rng.RandfRange(3, 5);
        float trunkRadius = _rng.RandfRange(0.15f, 0.25f);
        float canopyRadius = _rng.RandfRange(2, 3.5f);

        // Trunk with slight taper - OPTIMIZED with low poly count
        var trunk = new MeshInstance3D();
        var trunkMesh = new CylinderMesh();
        trunkMesh.TopRadius = trunkRadius * 0.7f;
        trunkMesh.BottomRadius = trunkRadius;
        trunkMesh.Height = trunkHeight;
        trunkMesh.RadialSegments = 6; // Reduced from 8 for performance
        trunk.Mesh = trunkMesh;
        trunk.MaterialOverride = _trunkMat;
        trunk.Position = new Vector3(0, trunkHeight / 2, 0);
        trunk.CastShadow = GeometryInstance3D.ShadowCastingSetting.On;
        tree.AddChild(trunk);

        // Canopy - Enhanced with clustered leaf arrangement for realism
        int canopyLayers = 3; // Increased for better appearance
        int clumpsPerLayer = 4; // Add leaf clumps for realistic look
        
        for (int i = 0; i < canopyLayers; i++)
        {
            float layerHeight = trunkHeight + i * 0.7f + 0.8f;
            float layerRadius = canopyRadius * (1 - i * 0.2f);
            
            // Create multiple leaf clumps per layer for natural clustering
            for (int clump = 0; clump < clumpsPerLayer; clump++)
            {
                var canopy = new MeshInstance3D();
                var canopyMesh = new SphereMesh();
                float clumpSize = layerRadius * _rng.RandfRange(0.35f, 0.5f);
                canopyMesh.Radius = clumpSize;
                canopyMesh.Height = clumpSize * 1.3f;
                canopyMesh.RadialSegments = 8;
                canopyMesh.Rings = 6;
                canopy.Mesh = canopyMesh;

                // Create realistic leaf material with variation
                var leafMat = new StandardMaterial3D();
                leafMat.AlbedoColor = new Color(
                    0.16f + _rng.RandfRange(0, 0.08f),
                    0.42f + _rng.RandfRange(0, 0.12f),
                    0.1f + _rng.RandfRange(0, 0.08f)
                );
                leafMat.Roughness = 0.75f;
                // Add subsurface scattering for leaf translucency
                leafMat.SubsurfScatterEnabled = true;
                leafMat.SubsurfScatterStrength = 0.12f;
                leafMat.NormalEnabled = true;
                leafMat.NormalScale = 0.6f;
                leafMat.Uv1Scale = new Vector3(4, 4, 4);
                canopy.MaterialOverride = leafMat;
                canopy.CastShadow = GeometryInstance3D.ShadowCastingSetting.On;

                // Position clumps in a circular pattern around trunk
                float angle = clump * Mathf.Tau / clumpsPerLayer + _rng.RandfRange(-0.3f, 0.3f);
                float distance = layerRadius * _rng.RandfRange(0.2f, 0.5f);
                canopy.Position = new Vector3(
                    Mathf.Cos(angle) * distance,
                    layerHeight + _rng.RandfRange(-0.2f, 0.2f),
                    Mathf.Sin(angle) * distance
                );
                tree.AddChild(canopy);
            }
        }

        // Collision
        var collision = new CollisionShape3D();
        var shape = new CylinderShape3D();
        shape.Height = trunkHeight;
        shape.Radius = trunkRadius;
        collision.Shape = shape;
        collision.Position = new Vector3(0, trunkHeight / 2, 0);
        tree.AddChild(collision);

        tree.Position = pos;
        AddChild(tree);
    }

    private void CreateStreetLights()
    {
        // Place street lights along roads
        var positions = new List<Vector3>();
        for (int i = -3; i <= 3; i++)
        {
            if (i != 0)
            {
                positions.Add(new Vector3(10, 0, i * 25));
                positions.Add(new Vector3(-10, 0, i * 25));
                positions.Add(new Vector3(i * 25, 0, 10));
                positions.Add(new Vector3(i * 25, 0, -10));
            }
        }

        // Create up to the configured number of street lights for performance
        int created = 0;
        foreach (var pos in positions)
        {
            if (created >= StreetLightsCount)
                break;
            CreateStreetLight(pos);
            created++;
        }
    }

    private void CreateStreetLight(Vector3 pos)
    {
        // Intentionally do not create street light poles to remove metal poles from the scene.
        // Street lights are disabled — keep function no-op to preserve call sites.
        return;
    }

    private void CreateBenches()
    {
        var benchPositions = new Vector3[]
        {
            new Vector3(15, 0, 8),
            new Vector3(-15, 0, 8),
            new Vector3(8, 0, 15),
            new Vector3(-8, 0, 15)
        };

        foreach (var pos in benchPositions)
        {
            CreateBench(pos);
        }
    }

    private void CreateBench(Vector3 pos)
    {
        var bench = new StaticBody3D();
        bench.Name = "Bench";

        var woodMat = new StandardMaterial3D();
        woodMat.AlbedoColor = new Color(0.4f, 0.3f, 0.2f);
        woodMat.Roughness = 0.8f;

        // Seat
        var seat = new MeshInstance3D();
        var seatMesh = new BoxMesh();
        seatMesh.Size = new Vector3(1.8f, 0.1f, 0.5f);
        seat.Mesh = seatMesh;
        seat.MaterialOverride = woodMat;
        seat.Position = new Vector3(0, 0.45f, 0);
        bench.AddChild(seat);

        // Back
        var back = new MeshInstance3D();
        var backMesh = new BoxMesh();
        backMesh.Size = new Vector3(1.8f, 0.5f, 0.08f);
        back.Mesh = backMesh;
        back.MaterialOverride = woodMat;
        back.Position = new Vector3(0, 0.7f, -0.22f);
        back.RotationDegrees = new Vector3(-10, 0, 0);
        bench.AddChild(back);

        // Legs
        for (int i = 0; i < 2; i++)
        {
            var leg = new MeshInstance3D();
            var legMesh = new BoxMesh();
            legMesh.Size = new Vector3(0.08f, 0.45f, 0.5f);
            leg.Mesh = legMesh;
            leg.MaterialOverride = woodMat;
            leg.Position = new Vector3((i - 0.5f) * 1.5f, 0.225f, 0);
            bench.AddChild(leg);
        }

        // Collision
        var collision = new CollisionShape3D();
        var shape = new BoxShape3D();
        shape.Size = new Vector3(1.8f, 0.8f, 0.6f);
        collision.Shape = shape;
        collision.Position = new Vector3(0, 0.4f, 0);
        bench.AddChild(collision);

        bench.Position = pos;
        AddChild(bench);
    }

    private void CreateTrashCans()
    {
        var positions = new Vector3[]
        {
            new Vector3(12, 0, 12),
            new Vector3(-12, 0, 12),
            new Vector3(12, 0, -12),
            new Vector3(-12, 0, -12)
        };

        foreach (var pos in positions)
        {
            var trashCan = new StaticBody3D();
            trashCan.Name = "TrashCan";

            var mesh = new MeshInstance3D();
            var canMesh = new CylinderMesh();
            canMesh.TopRadius = 0.3f;
            canMesh.BottomRadius = 0.25f;
            canMesh.Height = 0.9f;
            mesh.Mesh = canMesh;
            // Use a non-metal material for trash cans to avoid metal poles appearance
            mesh.MaterialOverride = _concreteMat;
            mesh.Position = new Vector3(0, 0.45f, 0);
            trashCan.AddChild(mesh);

            var collision = new CollisionShape3D();
            var shape = new CylinderShape3D();
            shape.Radius = 0.3f;
            shape.Height = 0.9f;
            collision.Shape = shape;
            collision.Position = new Vector3(0, 0.45f, 0);
            trashCan.AddChild(collision);

            trashCan.Position = pos;
            AddChild(trashCan);
        }
    }

    private void CreateParkedVehicles()
    {
        var carPositions = new Vector3[]
        {
            new Vector3(20, 0, 5),
            new Vector3(25, 0, 5),
            new Vector3(-20, 0, -5),
            new Vector3(-25, 0, -5),
            new Vector3(5, 0, 20),
            new Vector3(5, 0, 25)
        };

        foreach (var pos in carPositions)
        {
            CreateCar(pos, _rng.RandfRange(0, 360));
        }
    }

    private void CreateCar(Vector3 pos, float rotation)
    {
        var car = new StaticBody3D();
        car.Name = "Car";

        // Random car color
        var carColors = new Color[]
        {
            new Color(0.8f, 0.2f, 0.2f),
            new Color(0.2f, 0.3f, 0.8f),
            new Color(0.9f, 0.9f, 0.9f),
            new Color(0.1f, 0.1f, 0.1f),
            new Color(0.2f, 0.5f, 0.2f)
        };
        var carMat = new StandardMaterial3D();
        carMat.AlbedoColor = carColors[_rng.RandiRange(0, carColors.Length - 1)];
        carMat.Metallic = 0.7f;
        carMat.Roughness = 0.3f;

        // Body
        var body = new MeshInstance3D();
        var bodyMesh = new BoxMesh();
        bodyMesh.Size = new Vector3(2, 0.8f, 4.5f);
        body.Mesh = bodyMesh;
        body.MaterialOverride = carMat;
        body.Position = new Vector3(0, 0.6f, 0);
        car.AddChild(body);

        // Cabin
        var cabin = new MeshInstance3D();
        var cabinMesh = new BoxMesh();
        cabinMesh.Size = new Vector3(1.8f, 0.6f, 2f);
        cabin.Mesh = cabinMesh;
        cabin.MaterialOverride = _glassMat;
        cabin.Position = new Vector3(0, 1.1f, -0.3f);
        car.AddChild(cabin);

        // Wheels
        var wheelPositions = new Vector3[]
        {
            new Vector3(0.9f, 0.3f, 1.3f),
            new Vector3(-0.9f, 0.3f, 1.3f),
            new Vector3(0.9f, 0.3f, -1.3f),
            new Vector3(-0.9f, 0.3f, -1.3f)
        };

        var wheelMat = new StandardMaterial3D();
        wheelMat.AlbedoColor = new Color(0.15f, 0.15f, 0.15f);
        wheelMat.Roughness = 0.9f;

        foreach (var wheelPos in wheelPositions)
        {
            var wheel = new MeshInstance3D();
            var wheelMesh = new CylinderMesh();
            wheelMesh.TopRadius = 0.3f;
            wheelMesh.BottomRadius = 0.3f;
            wheelMesh.Height = 0.2f;
            wheel.Mesh = wheelMesh;
            wheel.MaterialOverride = wheelMat;
            wheel.Position = wheelPos;
            wheel.RotationDegrees = new Vector3(0, 0, 90);
            car.AddChild(wheel);
        }

        // Collision
        var collision = new CollisionShape3D();
        var shape = new BoxShape3D();
        shape.Size = new Vector3(2, 1.5f, 4.5f);
        collision.Shape = shape;
        collision.Position = new Vector3(0, 0.75f, 0);
        car.AddChild(collision);

        car.Position = pos;
        car.RotationDegrees = new Vector3(0, rotation, 0);
        AddChild(car);
    }

    public override void _ExitTree()
    {
        try
        {
            _brickMat?.Dispose(); _brickMat = null;
            _concreteMat?.Dispose(); _concreteMat = null;
            _glassMat?.Dispose(); _glassMat = null;
            _roofMat?.Dispose(); _roofMat = null;
            _trunkMat?.Dispose(); _trunkMat = null;
            _leavesMat?.Dispose(); _leavesMat = null;
            _asphaltMat?.Dispose(); _asphaltMat = null;
        }
        catch (System.Exception) { }
        base._ExitTree();
    }
}
