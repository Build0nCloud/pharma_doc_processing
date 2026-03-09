"""
Document Generation System - CLI Entry Point

This is the main entry point for the modular document generation system.
It uses specialized agents orchestrated by the DocumentGenerator class.
"""
import argparse
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

from api.config import Config
from api.generator import DocumentGenerator
from api.exceptions import DocumentGenerationError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description='Generate technical documents using AI agents')
    
    parser.add_argument('--category', '-c', required=True,
                       help='Document category (must match sample-docs index)')
    
    parser.add_argument('--objective', '-o', required=True,
                       help='Document objective/purpose')
    
    parser.add_argument('--scope', required=False, default=None,
                       help='Document scope (optional - if not provided, will be generated)')
    
    parser.add_argument('--site', '-s', default="",
                       help='Site filter for background content')
    
    parser.add_argument('--line', '-l', default="",
                       help='Line filter for background content')
    
    parser.add_argument('--module', '-m', default="",
                       help='Module filter for background content')
    
    parser.add_argument('--output', '-f', 
                       default=None,
                       help='Output file path (default: auto-generated)')
    
    parser.add_argument('--max-iterations', '-i', type=int, default=3,
                       help='Maximum refinement iterations (default: 3)')
    
    parser.add_argument('--use-guidance', '--guidance', action='store_true', default=True,
                       help='Enable procedural guidance agent (default: enabled)')
    
    parser.add_argument('--no-guidance', '--no-g', action='store_false', dest='use_guidance',
                       help='Disable procedural guidance agent')
    
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], 
                       default='INFO',
                       help='Set logging level (default: INFO)')
    
    return parser.parse_args()


def validate_environment(config: Config) -> bool:
    """Validate that required environment variables are set.
    
    Args:
        config (Config): Configuration instance to validate.
    
    Returns:
        bool: True if all required variables are set, False otherwise.
    """
    missing_vars = []
    
    # Required variables
    required_vars = [
        ("AWS_REGION", config.aws_region),
        ("BEDROCK_MODEL_ID", config.bedrock_model_id),
        ("BACKGROUND_KNOWLEDGE_BASE_ID", config.background_knowledge_base_id),
        ("SAMPLES_KNOWLEDGE_BASE_ID", config.samples_knowledge_base_id),
        ("S3_BUCKET_NAME", config.s3_bucket_name),
    ]
    
    for var_name, var_value in required_vars:
        if not var_value:
            missing_vars.append(var_name)
    
    if missing_vars:
        logger.error("Missing required environment variables:")
        for var in missing_vars:
            logger.error(f"   - {var}")
        return False
    
    # Optional: S3 bucket for module diagrams
    if not config.s3_bucket_name:
        logger.warning("S3_BUCKET_NAME not set - module diagrams will not be available")
    
    logger.info("Environment validation passed")
    return True


def main() -> int:
    """Main entry point for the document generation system.
    
    Returns:
        int: Exit code (0 for success, 1 for failure).
    """
    try:
        args = parse_arguments()
        
        # Set logging level based on command line argument
        logger.setLevel(getattr(logging, args.log_level))
        logging.getLogger().setLevel(getattr(logging, args.log_level))
        
        logger.info("="*60)
        logger.info("AI DOCUMENT GENERATION SYSTEM (Modular)")
        logger.info("="*60)
        
        # Initialize configuration
        config = Config()
        config.validate()
        
        # Validate environment
        if not validate_environment(config):
            return 1
        
        # Generate output filename if not provided
        if not args.output:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_category = re.sub(r'[^a-zA-Z0-9_-]', '_', args.category)
            args.output = f"generated_doc_{safe_category}_{timestamp}.docx"
        
        # Ensure output directory exists
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize generator with configuration
        generator = DocumentGenerator(config, use_guidance=args.use_guidance)
        
        # Print guidance status
        if args.use_guidance:
            logger.info("Procedural guidance agent: ENABLED")
        else:
            logger.info("Procedural guidance agent: DISABLED")
        
        # Generate document
        context = generator.generate_document(
            document_category=args.category,
            objective=args.objective,
            site=args.site,
            line=args.line,
            module=args.module,
            user_scope=args.scope
        )
        
        # Export to .docx
        generator.export_to_docx(context, args.output)
        
        # Generate document usage report
        generator.print_document_usage_report()
        
        logger.info("\n" + "="*60)
        logger.info("DOCUMENT GENERATION COMPLETE!")
        logger.info("="*60)
        logger.info(f"Output file: {args.output}")
        logger.info(f"Sections generated: {len(context.sections)}")
        logger.info(f"Iterations used: {context.iteration_count + 1}")
        logger.info("="*60)
        
        return 0
        
    except KeyboardInterrupt:
        logger.warning("\nOperation cancelled by user.")
        return 1
    except DocumentGenerationError as e:
        logger.error(f"Document generation error: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Unexpected error during document generation: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
